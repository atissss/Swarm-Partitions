from pyproj import Transformer
from shapely.geometry import box

from mission_partitioner.simulation import run_simulation
from mission_partitioner.survivors import SurvivorRegistry

TO_M = Transformer.from_crs("epsg:4326", "epsg:32643", always_xy=True)
TO_LL = Transformer.from_crs("epsg:32643", "epsg:4326", always_xy=True)


def test_all_detected_and_kit_limit_respected(tmp_path):
    x, y = TO_M.transform(77.55, 28.55)
    parts = [box(x + i * 64, y, x + (i + 1) * 64, y + 316) for i in range(5)]  # ~10 ha
    reg = SurvivorRegistry(TO_M, tmp_path / "s.json")
    run_simulation(partitions=parts, predetermined_nogo=[], dynamic_nogo=[], registry=reg,
                   to_meters=TO_M, to_latlon=TO_LL, animate=False)
    assert len(reg.survivors) == 10
    for drone in range(1, 6):
        assert sum(s.supplied_by == drone for s in reg.survivors) <= 2
