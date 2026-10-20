import importlib.util
from pathlib import Path

from mlab.data import load

spec = importlib.util.spec_from_file_location("conv", Path(__file__).parent.parent / "scripts" / "convert_ml100k.py")
conv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(conv)


def test_convert_round_trips_into_mlab_loader(tmp_path):
    src = tmp_path / "ml-100k"
    src.mkdir()
    (src / "u.genre").write_text("unknown|0\nAction|1\nComedy|2\n\n", encoding="latin-1")
    (src / "u.item").write_text("1|Toy Story (1995)|01-Jan-1995||http://x|0|0|1\n2|Heat (1995)|01-Jan-1995||http://y|0|1|0\n"
                                "3|Mystery (1990)|01-Jan-1990||http://z|1|0|0\n", encoding="latin-1")
    (src / "u.data").write_text("1\t1\t5\t881250949\n2\t2\t3\t881250950\n")
    ratings, movies, tags = load(conv.convert(src, tmp_path / "out"))
    assert [(r.user, r.item, r.value, r.ts) for r in ratings] == [(1, 1, 5.0, 881250949), (2, 2, 3.0, 881250950)]
    by = {m.item: m for m in movies}
    assert by[1].genres == ("Comedy",) and by[1].year == 1995 and by[2].genres == ("Action",)
    assert by[3].genres == () and tags == {}
