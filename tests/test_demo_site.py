"""The static demo site only points at files that exist."""

from __future__ import annotations

import json
from html import escape
import re
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "demo-site"
SKIP_PREFIXES = ("#", "mailto:", "data:", "javascript:")


class _Refs(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.refs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for key, value in attrs:
            if key in {"href", "src", "poster"} and value:
                self.refs.append(value)


def _html_refs(path: Path) -> list[str]:
    parser = _Refs()
    parser.feed(path.read_text(encoding="utf-8"))
    return parser.refs


def _css_refs(text: str) -> list[str]:
    return [match.group(1) for match in re.finditer(r"""url\((?:['"]?)([^'")]+)(?:['"]?)\)""", text)]


def _resolve(page: Path, ref: str) -> Path | None:
    if ref.startswith(SKIP_PREFIXES) or ref.startswith(("http://", "https://", "/_vercel/")):
        return None
    if ref.startswith("/"):
        return ROOT / ref.lstrip("/")
    return (page.parent / ref).resolve()


def test_demo_site_references_exist():
    assert ROOT.is_dir(), "demo-site/ is missing; run make demo-site"
    missing: list[str] = []
    pages = list(ROOT.rglob("*.html")) + list(ROOT.rglob("*.css"))
    assert pages, "demo-site has no pages"
    for page in pages:
        refs = _html_refs(page) if page.suffix == ".html" else _css_refs(page.read_text(encoding="utf-8"))
        for ref in refs:
            target = _resolve(page, ref.split("#", 1)[0])
            if target is None:
                continue
            if target.is_dir():
                target = target / "index.html"
            if not target.is_file():
                missing.append(f"{page.relative_to(ROOT)} -> {ref}")
    assert missing == []


def test_demo_site_does_not_call_the_viewer_api():
    text = "\n".join(path.read_text(encoding="utf-8") for path in ROOT.rglob("*.html"))
    assert "/api/" not in text
    assert "localhost" not in text
    assert "127.0.0.1" not in text


GITHUB = "https://github.com/jerrydjin/interpretableintelligence"
NAV = ["/explore/", "/live/", "/start/", "/blog/", GITHUB]
PAGES = {
    "index.html": None,
    "explore/index.html": "/explore/",
    "explore/vjepa2-vitl/L16/270/index.html": "/explore/",
    "start/index.html": "/start/",
    "blog/index.html": "/blog/",
    "blog/groot-1028/index.html": "/blog/",
    "live/index.html": "/live/",
    "live/robot.html": "/live/",
}


def _repo() -> Path:
    return Path(__file__).resolve().parents[1]


def _text(html: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))


def _nav(page: str) -> str:
    return re.search(r'<nav class="site-nav"[^>]*>(.*?)</nav>', page, re.S).group(1)


def _summary() -> dict:
    return json.loads((_repo() / "demo-data" / "groot" / "groot-1028-ablate-summary.json").read_text(encoding="utf-8"))


def _row(summary: dict, cond: str) -> dict:
    return next(row for row in summary["table"] if row["cond"] == cond)


def test_every_page_shares_one_header_and_one_stylesheet():
    for name, current in PAGES.items():
        page = (ROOT / name).read_text(encoding="utf-8")
        nav = _nav(page)
        assert re.findall(r'href="([^"]+)"', nav) == NAV, name
        marked = re.findall(r'href="([^"]+)" aria-current="page"', nav)
        assert marked == ([current] if current else []), name
        sheets = re.findall(r'rel="stylesheet" href="([^"]+)"', page)
        assert sheets[0].endswith("static/site.css"), name
        assert "demo.css" not in page and "static/style.css" not in page, name
    assert not (ROOT / "static" / "demo.css").exists()
    assert not (ROOT / "static" / "style.css").exists()


def test_every_page_loads_vercel_analytics_once():
    from interpretableintelligence.export_site import ANALYTICS

    for path in ROOT.rglob("*.html"):
        page = path.read_text(encoding="utf-8")
        if 'http-equiv="refresh"' in page:
            continue
        assert page.count('src="/_vercel/insights/script.js"') == 1, path
        head = page.split("</head>", 1)[0]
        assert ANALYTICS in head, path


def test_cut_pages_forward_to_where_they_went():
    from interpretableintelligence.export_site import REDIRECTS

    for old in ("droid", "fake", "demos", "picker", "results", "vjepa", "groot"):
        page = (ROOT / old / "index.html").read_text(encoding="utf-8")
        assert f'http-equiv="refresh" content="0; url={REDIRECTS[old]}"' in page
        assert sorted(p.name for p in (ROOT / old).iterdir()) == ["index.html"], old


def test_home_leads_with_the_switch():
    page = (ROOT / "index.html").read_text(encoding="utf-8")
    text = _text(page)
    assert 'href="/live/" data-testid="cta"' in page
    assert 'href="/start/"' in page and 'href="/explore/"' in page and 'href="/blog/"' in page  # in the nav
    from interpretableintelligence.export_site import HERO_PACK, HERO_SAMPLE, _pct

    # The picture is one of the playground pack's own samples, and its numbers are the playground's
    # own baked opening move on it (instant.json): the switch moves the word, a random one does not.
    pack_dir = ROOT / "live" / "packs" / HERO_PACK
    samples = json.loads((pack_dir / "pack.json").read_text(encoding="utf-8"))["samples"]
    assert HERO_SAMPLE in {s["clip_id"] for s in samples}
    flip = json.loads((pack_dir / "instant.json").read_text(encoding="utf-8"))["samples"][HERO_SAMPLE]["flip"]
    word = json.loads((pack_dir / "vocab.json").read_text(encoding="utf-8"))[flip["word"]]
    # The picture opens the playground on that same switch; the button opens it on what lights up.
    assert f'href="/live/#p={HERO_SAMPLE}&amp;w={word}" data-testid="hero-picture"' in page
    # The answer card is the playground's own (static/drop.js), fed the baked words: as it is, with
    # the feature, with the random one. The feature moves the word, a random one does not.
    w = str(flip["word"])
    assert flip["boost"][w] > 2 * flip["control"]["prob"][w]
    assert '<script type="module" src="/static/hero.js"></script>' in page
    assert all((ROOT / "static" / f).is_file() for f in ("drop.js", "hero.js"))
    data = json.loads(re.search(r'<script type="application/json" id="hero-data">(.*?)</script>', page, re.S).group(1))
    assert data["word"] == word
    vocab = json.loads((pack_dir / "vocab.json").read_text(encoding="utf-8"))
    for kind, sparse in (("as", flip["prob"]), ("now", flip["boost"]), ("ctl", flip["control"]["prob"])):
        got = dict(data["states"][kind])
        assert got[word] == round(sparse[w], 6)
        assert [p for _, p in data["states"][kind]] == sorted(got.values(), reverse=True)
        assert set(got) == {vocab[int(i)] for i in sparse}
    assert data["states"]["now"][0][0] == word  # with the feature on, it is the word it sees most
    # The card opens as it is, nothing on (also without scripts): the word is there, still unlikely.
    card = re.search(r'data-testid="hero-card">(.*?)</div></div>', page, re.S).group(1)
    assert word in card and escape(_pct(flip["prob"][w])) in card and escape(_pct(flip["boost"][w])) not in card
    assert "kind: null" in (ROOT / "static" / "hero.js").read_text(encoding="utf-8")
    # Each feature is shown by where it lights up in other photos (the playground's gallery crops):
    # the one turned on and the random one, so a visitor sees what each is, not only a number.
    firsts = json.loads((pack_dir / "gallery" / "firsts.json").read_text(encoding="utf-8"))
    for kind, feature in (("after", flip["on"][0]), ("control", flip["control"]["ids"][0])):
        shown = [re.search(r"/(gallery/[^/]+)$", c["src"]).group(1) for c in data["crops"][kind]]
        assert shown and shown == [firsts["pictures"][t[0]] for t in firsts["top"][str(feature)][: len(shown)]]
        assert all((ROOT / "live" / "packs" / HERO_PACK / s).is_file() for s in shown)
    for gone in ("/droid/", "/results/", "/demos/", "/fake/", "/picker/", "Synthetic", 'data-testid="doors"'):
        assert gone not in page
    assert "\u2014" not in page
    assert "mailto:" not in page and not re.search(r"[\w.+-]+@[\w.-]+\.\w+", text)
    assert "$" not in text


def test_start_page_commands_exist():
    from typer.main import get_command

    from interpretableintelligence.cli import app

    cli = set(get_command(app).commands)
    page = (ROOT / "start" / "index.html").read_text(encoding="utf-8")
    text = _text(page)
    assert "uv sync" in text and "uv run ii try" in text and "ii run hf" in text and "ii get-clips" in text
    named = set(re.findall(r'data-cmd="([^"]+)"', page))
    assert named <= cli
    commands = re.search(r'<ul class="commands" data-testid="commands">(.*?)</ul>', page, re.S).group(1)
    assert set(re.findall(r'data-cmd="([^"]+)"', commands)) == {"run", "view", "rollouts", "validate"}
    assert "\u2014" not in page


def test_blog_post_reads_every_number_from_the_result_files():
    summary = _summary()
    groot = _repo() / "demo-data" / "groot"
    built = ROOT / "blog" / "groot-1028" / "groot-1028-ablate-summary.json"
    assert built.read_bytes() == (groot / "groot-1028-ablate-summary.json").read_bytes()
    page = (ROOT / "blog" / "groot-1028" / "index.html").read_text(encoding="utf-8")
    text = _text(page)
    baseline, single = _row(summary, "baseline"), _row(summary, "A-cand-720")
    controls = [row for row in summary["table"] if "-ctrl" in row["cond"]]
    matched = [row for row in controls if row["cond"].startswith("A-ctrl")]
    fell = sum(row["verdict"] == "fall" for row in controls)
    assert (
        f"Switching feature 720 off dropped success from {baseline['successes']}/{baseline['n']} "
        f"to {single['successes']}/{single['n']}."
    ) in text
    assert f"{sum(r['verdict'] == 'fall' for r in matched)} of {len(matched)} matched random features" in text
    assert f"{fell} of {len(controls)} random controls fell" in text
    assert summary["real"] is False and "real=false" in text
    assert 'data-testid="post-verdict">neither candidate passed it<' in page
    assert f"{summary['episodes_logged']} rollouts in total." in text
    for row in summary["table"]:
        assert f"{row['cond']} {row['successes']}/{row['n']}" in text
    recon = json.loads((groot / "recon-only-summary.json").read_text(encoding="utf-8"))["recon_check"]
    assert f"identical to the baseline in {recon['n_identical_actions']} of {recon['n_compared_with_baseline']}" in text
    sae = json.loads((groot / "sae-heldout-eval.json").read_text(encoding="utf-8"))
    assert f"held-out explained variance {sae['heldout']['ev_raw']:.3f}" in text
    assert sae["loss_recovered"] is None and "loss_recovered: not measured" in text
    assert "ablate_v9.py" in page
    lower = text.lower()
    for claim in ("causes failure", "caused the failure", "failure cause"):
        assert claim not in lower
    assert "\u2014" not in page


def test_blog_post_stop_rule_matches_the_runner():
    from interpretableintelligence.export_site import _sprt_spec

    spec = _sprt_spec()
    page = (ROOT / "blog" / "groot-1028" / "index.html").read_text(encoding="utf-8")
    assert f'data-stop-rule="{spec["stop_rule"]}"' in page
    assert f"Rise compares {spec['p0']} with {spec['p1_rise']}." in page


def test_export_site_regenerates_the_committed_site(tmp_path):
    """The committed demo-site is exactly what ii export-site writes, live playground aside."""
    from interpretableintelligence.export_site import export_site

    out = tmp_path / "site"
    export_site(out)
    generated = {p.relative_to(out) for p in out.rglob("*") if p.is_file()}
    committed = {
        p.relative_to(ROOT)
        for p in ROOT.rglob("*")
        if p.is_file() and p.relative_to(ROOT).parts[0] not in ("live", "vercel.json")
    }
    assert generated == committed
    for rel in generated:
        assert (out / rel).read_bytes() == (ROOT / rel).read_bytes(), rel


def _scoreboard() -> dict:
    return json.loads((_repo() / "demo-data" / "vjepa-slim" / "scoreboard.json").read_text(encoding="utf-8"))


def test_explore_lists_every_scored_feature_from_the_scoreboard():
    board = _scoreboard()
    page = (ROOT / "explore" / "index.html").read_text(encoding="utf-8")
    listed = re.search(r'<ul class="rows" data-testid="feature-list">(.*?)</ul>', page, re.S).group(1)
    lead = re.search(r'<a class="lead" href="/explore/vjepa2-vitl/L16/(\d+)/"', page)
    ids = [int(i) for i in re.findall(r'href="/explore/vjepa2-vitl/L16/(\d+)/"', listed)]
    ids += [int(lead.group(1))] if lead else []
    assert sorted(ids) == sorted(int(f["id"]) for f in board["features"])
    names = re.findall(r'<span class="row-name">([^<]+)</span>', listed)
    assert len(names) == len(ids) - (1 if lead else 0)
    for row in board["features"]:
        passed = sum(
            [row["distinct_clips_top20"] >= 5, bool(row["label_holds_heldout"]), row["random_percentile"] >= 95, row["absent_in_random_init"] is True]
        )
        assert f'aria-label="Evidence: {passed} of 4 checks"' in page
    assert "\u2014" not in page


def test_feature_pages_read_their_checks_from_the_scoreboard():
    from interpretableintelligence.site_explore import display_name

    for row in _scoreboard()["features"]:
        page = (ROOT / "explore" / "vjepa2-vitl" / "L16" / str(row["id"]) / "index.html").read_text(encoding="utf-8")
        text = _text(page)
        checks = re.search(r'<ul class="checks" data-testid="checks">(.*?)</ul>', page, re.S).group(1)
        states = re.findall(r'class="check check-(\w+)"', checks)
        expected = [
            "pass" if row["distinct_clips_top20"] >= 5 else "fail",
            "pass" if row["label_holds_heldout"] else "fail",
            "pass" if row["random_percentile"] >= 95 else "fail",
            "pending" if row["absent_in_random_init"] is None else ("pass" if row["absent_in_random_init"] else "fail"),
        ]
        assert states == expected, row["id"]
        assert f"{row['distinct_clips_top20']} of its top 20 moments" in text
        assert f"of {row['n_random']} matched random features" in text
        assert f"#{row['id']}" in text
        assert display_name(row["label"])[0].split(",")[0] in text
        assert (ROOT / "explore" / "media" / f"feature_{int(row['id']):05d}.png").is_file()
        assert "\u2014" not in page


def test_explore_names_are_short_and_distinct_where_they_can_be():
    from interpretableintelligence.site_explore import display_name, load_run

    assert display_name("robot gripper / wrist (end effector and its cable)") == ("Robot gripper / wrist", "content")
    assert display_name("positional: band around row h~9, scattered along it") == ("Band around row 9", "position")
    assert display_name("positional: last tubelet (t=7), scattered tokens", 2) == ("Last frames, scattered tokens", "position")
    run = load_run(_repo() / "demo-data" / "vjepa-slim")
    position = [f["name"] for f in run["features"] if f["kind"] == "position"]
    assert len(position) == len(set(position))


def test_robot_tab_pack_is_whole():
    """The playground's robot tab (live/robot.html, `ii export-world`): every file it points at exists,
    every feature it names has crops, and every frame has every button."""
    pack_dir = ROOT / "live" / "packs" / "vjepa2ac-droid"
    pack = json.loads((pack_dir / "pack.json").read_text(encoding="utf-8"))
    assert pack["format"] == "ii-world-pack" and pack["version"] == 1
    buttons = {b["id"] for b in pack["buttons"]}
    assert buttons == {"real", "forward", "back", "left", "right", "up", "down", "close", "open"}
    cells = pack["model"]["grid"]["h"] * pack["model"]["grid"]["w"]
    for fid, feature in pack["features"].items():
        for crop in feature["crops"]:
            assert (pack_dir / crop["src"]).is_file(), fid
    assert set(map(str, pack["always_on"])) <= set(pack["features"])
    for clip in pack["clips"]:
        frames = json.loads((pack_dir / clip["file"]).read_text(encoding="utf-8"))["frames"]
        assert [f["t"] for f in frames] == [f["t"] for f in clip["frames"]]
        for frame in frames:
            assert (pack_dir / frame["img"]).is_file()
            assert set(frame["buttons"]) == buttons
            for item in frame["lit"]:
                assert str(item["id"]) in pack["features"] and len(item["map"]) == cells
            for b in frame["buttons"].values():
                assert len(b["map"]) == cells and all(str(i) in pack["features"] for i, _ in b["top"])
    page = (ROOT / "live" / "robot.html").read_text(encoding="utf-8")
    assert 'href="robot.html" aria-current="page"' in page
    assert 'href="robot.html"' in (ROOT / "live" / "index.html").read_text(encoding="utf-8")
