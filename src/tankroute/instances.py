"""The benchmark: where it comes from, how it is fetched, how it is read.

Nothing is committed with this repository. Everything is downloaded from the
instance library maintained by Leandro C. Coelho, which hosts the multi-vehicle
inventory-routing instances of Archetti, Bertazzi, Laporte and Speranza together
with the best known solution values reported in the literature.

Using a published benchmark rather than invented data is the point: every number
this project reports can be set against a value someone else published, so a
claim of improvement is checkable instead of self-assessed.

Checked 11 December 2026.
"""

from __future__ import annotations

import io
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
INSTANCE_DIR = RAW / "instances"

USER_AGENT = "tankroute/0.1 (research prototype; contact via repository)"

BASE = "http://www.leandro-coelho.com/wp-content/uploads"

SOURCES: dict[str, str] = {
    "instances_irp.zip": f"{BASE}/2012/06/instances_irp.zip",
    "best_known_small.txt": f"{BASE}/2012/07/basic_small.txt",
}

#: The archive also ships a workbook of single-vehicle branch-and-cut results.
#: Those are deliberately not used as reference values here: a plan legal under
#: this model, and verified by the independent feasibility check, costs less
#: than the single-vehicle figure on the smallest instance, which means that
#: table scores a tighter variant of the problem than the maximum-level policy
#: modelled in ``model``. The multi-vehicle table does agree — exactly, on that
#: same instance — so it is the one every gap in this project is measured
#: against. Quoting a reference value from a different variant would make every
#: comparison meaningless in a way no amount of care elsewhere could fix.
UNUSED_REFERENCE = "solutions_irp.zip (single-vehicle branch-and-cut results)"

CITATION = (
    "Archetti, C., Bertazzi, L., Laporte, G. and Speranza, M.G. multi-vehicle "
    "inventory-routing instances, distributed through the instance library of "
    "Leandro C. Coelho at leandro-coelho.com/instances/inventory-routing/."
)

#: The four instance families: routing cost high or low, horizon 3 or 6 periods.
FAMILIES = ("highcost_H3", "highcost_H6", "lowcost_H3", "lowcost_H6")


@dataclass(frozen=True)
class Instance:
    """One inventory-routing problem.

    A single supplier produces at a constant rate and holds stock. Every
    customer drains its tank at a constant rate, cannot exceed ``capacity`` and
    must not run dry. Over ``horizon`` periods a fleet of identical vehicles
    makes deliveries from the supplier. The cost is the distance travelled plus
    the stock held, at the supplier and at every customer, in every period.
    """

    name: str
    family: str
    horizon: int
    vehicle_capacity: float
    #: Coordinates, supplier first then customers.
    coords: np.ndarray
    supplier_start: float
    supplier_production: float
    supplier_holding: float
    start_level: np.ndarray
    max_level: np.ndarray
    min_level: np.ndarray
    demand: np.ndarray
    holding: np.ndarray

    @property
    def n_customers(self) -> int:
        return len(self.demand)

    def capacity_per_vehicle(self, fleet: int) -> float:
        """How much one vehicle may carry when the fleet has ``fleet`` of them.

        The multi-vehicle results published for these instances share the single
        vehicle's capacity across the fleet rather than giving every vehicle the
        full load. That is why the published cost *rises* as vehicles are added:
        the same product has to be moved in more, smaller rounds. Reading it the
        other way round makes a two-vehicle plan look cheaper than the proven
        single-vehicle optimum, which is how the convention was caught here.
        """
        if fleet < 1:
            raise ValueError("a fleet needs at least one vehicle")
        return self.vehicle_capacity / fleet

    @property
    def customers(self) -> range:
        """Customer indices into the coordinate array; 0 is the supplier."""
        return range(1, self.n_customers + 1)

    @property
    def distance(self) -> np.ndarray:
        return _distance_matrix(self.coords)


@lru_cache(maxsize=256)
def _distance_matrix_cached(key: tuple) -> np.ndarray:
    coords = np.asarray(key, dtype=float).reshape(-1, 2)
    difference = coords[:, None, :] - coords[None, :, :]
    exact = np.sqrt((difference**2).sum(axis=-1))
    return np.floor(exact + 0.5)


def _distance_matrix(coords: np.ndarray) -> np.ndarray:
    """Travel cost between every pair of locations, as the benchmark defines it.

    The instance readme is explicit: the cost is the Euclidean distance rounded
    to the nearest integer. Leaving it unrounded makes every solution look a few
    per cent cheaper than the published figures and quietly invalidates the
    whole comparison, so the rounding is done here and tested.

    A real fleet drives roads, not straight lines. That difference is not hidden
    in this function; it is made visible in ``twin``.
    """
    return _distance_matrix_cached(tuple(map(tuple, coords)))


def _get(url: str, timeout: int = 120, attempts: int = 5) -> bytes:
    import time

    delay = 2.0
    for attempt in range(1, attempts + 1):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
            if attempt == attempts:
                raise
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(f"unreachable: {url}")


def fetch() -> dict[str, int]:
    """Download the benchmark archive and the published best-known tables."""
    RAW.mkdir(parents=True, exist_ok=True)
    INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}

    for name, url in SOURCES.items():
        target = RAW / name
        if not target.exists() or target.stat().st_size == 0:
            target.write_bytes(_get(url))
        counts[name] = target.stat().st_size

    archive = zipfile.ZipFile(RAW / "instances_irp.zip")
    written = 0
    for member in archive.namelist():
        if not member.endswith(".zip"):
            continue
        family = member.replace("Instances_", "").replace(".zip", "")
        inner = zipfile.ZipFile(io.BytesIO(archive.read(member)))
        for entry in inner.namelist():
            if not entry.endswith(".dat"):
                continue
            destination = INSTANCE_DIR / family / Path(entry).name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                destination.write_bytes(inner.read(entry))
                written += 1
    counts["instance_files_written"] = written
    counts["instance_files_total"] = len(list(INSTANCE_DIR.glob("*/*.dat")))
    return counts


def parse(path: Path, family: str = "") -> Instance:
    """Read one ``.dat`` file in the Archetti format.

    Header: number of locations, horizon, vehicle capacity.
    Supplier row: index, x, y, starting stock, production per period, unit cost.
    Customer row: index, x, y, starting stock, maximum level, minimum level,
    consumption per period, unit cost.
    """
    numbers = [line.split() for line in path.read_text().splitlines() if line.strip()]
    n_locations, horizon, capacity = int(numbers[0][0]), int(numbers[0][1]), float(numbers[0][2])

    supplier = numbers[1]
    rows = numbers[2 : 1 + n_locations]
    if len(rows) != n_locations - 1:
        raise ValueError(f"{path.name}: expected {n_locations - 1} customers, found {len(rows)}")

    coords = np.array(
        [[float(supplier[1]), float(supplier[2])]]
        + [[float(r[1]), float(r[2])] for r in rows],
        dtype=float,
    )
    return Instance(
        name=path.stem,
        family=family or path.parent.name,
        horizon=horizon,
        vehicle_capacity=capacity,
        coords=coords,
        supplier_start=float(supplier[3]),
        supplier_production=float(supplier[4]),
        supplier_holding=float(supplier[5]),
        start_level=np.array([float(r[3]) for r in rows]),
        max_level=np.array([float(r[4]) for r in rows]),
        min_level=np.array([float(r[5]) for r in rows]),
        demand=np.array([float(r[6]) for r in rows]),
        holding=np.array([float(r[7]) for r in rows]),
    )


def with_safety_stock(instance: Instance, periods: float) -> Instance:
    """The same problem, but every tank must keep ``periods`` days of cover.

    The benchmark lets a tank run to exactly empty, which no real operator
    would allow, because real consumption is not the constant rate the data
    assumes. Raising the minimum level is the cheapest lever a planner has, and
    making it a parameter is what turns a solver into something a planner can
    argue with.
    """
    from dataclasses import replace

    if periods < 0:
        raise ValueError("safety stock cannot be negative")
    floor = np.minimum(instance.demand * periods, instance.max_level)
    return replace(instance, min_level=floor, name=f"{instance.name}+s{periods:g}")


def available() -> list[Path]:
    return sorted(INSTANCE_DIR.glob("*/*.dat"))


def load(name: str, family: str) -> Instance:
    path = INSTANCE_DIR / family / f"{name}.dat"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run `tankroute fetch` first.")
    return parse(path, family)


def best_known() -> dict[tuple[str, str, int], float]:
    """Published best-known cost, keyed by (family, instance, vehicle count).

    The table covers fleets of two and three vehicles. Instance names in the
    table carry the family as a prefix, for example ``absH3high_1n5.dat``.
    """
    path = RAW / "best_known_small.txt"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run `tankroute fetch` first.")
    text = path.read_text(errors="ignore")
    out: dict[tuple[str, str, int], float] = {}
    for match in _rows(text):
        label, two, three = match
        family, name = _split_label(label)
        if family is None:
            continue
        for fleet, value in ((2, two), (3, three)):
            if value is not None:
                out[(family, name, fleet)] = value
    return out


def _rows(text: str):
    """Pull ``name value value`` triples out of the published table."""
    import re

    pattern = re.compile(r"(abs[A-Za-z0-9_]+\.dat)\s+([0-9.]+)\s+([0-9.]+)")
    for match in pattern.finditer(text.replace("\t", " ")):
        label = match.group(1)
        try:
            two = float(match.group(2))
            three = float(match.group(3))
        except ValueError:
            two = three = None
        yield label, two, three


def _split_label(label: str) -> tuple[str | None, str]:
    """``absH3high_1n5.dat`` to (``highcost_H3``, ``abs1n5``)."""
    stem = label[:-4] if label.endswith(".dat") else label
    if not stem.startswith("abs"):
        return None, stem
    body = stem[3:]
    for horizon in ("H3", "H6"):
        if body.startswith(horizon):
            rest = body[len(horizon) :]
            for cost in ("high", "low"):
                if rest.startswith(cost):
                    return f"{cost}cost_{horizon}", "abs" + rest[len(cost) :].lstrip("_")
    return None, stem
