from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from research.reader_diagnosis.package import sources as historical_sources
from research.reader_revision.datasets import ROOT


REPOSITORY = ROOT.parent.parent
DESTINATION = ROOT / "supplement.zip"
PAPER = ROOT / "paper"


def main():
    files = set(historical_sources())
    files.update(path for pattern in ("*.py", "*.json", "*.md") for path in ROOT.glob(pattern)
                 if path.name != "TMLR_REVIEW.md")
    files.update(PAPER / name for name in ("manuscript.tex", "two_sided.tex", "references.bib", "tmlr.sty",
                                           "tmlr.bst", "TMLR_STYLE_LICENSE",
                                           "single_image_cells.pdf", "structural_controls.pdf"))
    assert all(p.is_file() for p in files)
    temporary = DESTINATION.with_suffix(".tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(files):
            entry = ZipInfo(path.relative_to(REPOSITORY).as_posix(), date_time=(2026, 12, 2, 0, 0, 0))
            archive.writestr(entry, path.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=6)
    with ZipFile(temporary) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == len(files)
        assert all(not Path(name).is_absolute() and ".." not in Path(name).parts for name in archive.namelist())
    assert temporary.stat().st_size < 100_000_000
    temporary.replace(DESTINATION)
    print(DESTINATION.name, len(files), DESTINATION.stat().st_size)


if __name__ == "__main__":
    main()
