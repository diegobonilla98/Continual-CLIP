from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from research.reader_diagnosis.food_study import ROOT


REPOSITORY = ROOT.parent.parent
OUTPUT = ROOT / "supplement.zip"
GROUPS = {
    ".": ("encoder_utils.py", "requirements.txt"),
    "research/confirmation": ("*.py", "*.json", "DESIGN.md", "REPRODUCE.md", "*_DESIGN.md"),
    "research/final_study": ("*.py", "*_trials.json", "encoding.json", "results.json", "PROTOCOL.md",
                             "REPRODUCE.md", "INTEGRITY.md"),
    "research/review_followup": ("audit.py", "DESIGN.md", "diagnostics.json"),
    "research/reader_diagnosis": ("*.py", "*.json", "food_margins.npz", "CONFIRMATION_PROTOCOL.md",
                                  "CUBE_ANALYSIS.md", "REPRODUCE.md"),
    "research/reader_diagnosis/paper": ("*.tex", "references.bib", "tmlr.*", "TMLR_STYLE_LICENSE",
                                        "selector_transport.pdf", "grammar_priors.pdf"),
}


def sources():
    files = set()
    for package, patterns in GROUPS.items():
        base = REPOSITORY / package
        for pattern in patterns:
            matches = sorted(base.glob(pattern))
            if not matches:
                raise FileNotFoundError(base / pattern)
            files.update(p for p in matches if p.is_file())
    return sorted(files)


def main():
    files = sources()
    tmp = OUTPUT.with_suffix(".tmp")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            info = ZipInfo(path.relative_to(REPOSITORY).as_posix(), date_time=(2026, 12, 2, 0, 0, 0))
            archive.writestr(info, path.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=6)
    with ZipFile(tmp) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == len(files)
        assert all(not Path(name).is_absolute() and ".." not in Path(name).parts for name in archive.namelist())
    assert tmp.stat().st_size < 100_000_000
    tmp.replace(OUTPUT)
    print(f"{OUTPUT.name}: {len(files)} files, {OUTPUT.stat().st_size} bytes")


if __name__ == "__main__":
    main()
