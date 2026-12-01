import json
from pathlib import Path

from research.scan_product_candidates import collect


OUTPUT = Path(__file__).resolve().parent / "commons_other_candidates.json"
EVIDENCE = Path(__file__).resolve().parent / "other_date_evidence.json"
PAVILIONS = (
    "Japan", "France", "Italy", "Germany", "United States", "China", "Spain", "Austria",
    "Czech Republic", "Kuwait", "Switzerland", "Saudi Arabia", "United Arab Emirates", "Canada",
    "South Korea", "Netherlands", "United Kingdom", "Portugal", "Poland", "Belgium", "Australia",
)
CATEGORIES = (
    "Grand Ring, Expo 2025", "Gundam Next Future Pavilion", "Blue Ocean Dome", "Gas Pavilion Obake Wonderland",
    "Intuit Dome", "Adidas Arena", "Centre aquatique olympique (Saint-Denis)", "Centre aquatique olympique",
    "Edion Peace Wing Hiroshima", "LaLa arena TOKYO-BAY", "Aomori City Arena", "Aichi International Arena",
    "TOYOTA ARENA TOKYO", "Hill Dickinson Stadium", "Co-op Live", "Exterior of V&A East Storehouse",
    "2024 Summer Olympics cauldron (2024)", "2024 Summer Olympics cauldron (2025)",
    "Star of the Seas (ship, 2025)", "Disney Destiny (ship, 2025)", "Norwegian Aqua (ship, 2024)",
    "MSC World America (ship, 2024)", "Mein Schiff Flow (ship, 2026)", "Mein Schiff Relax (ship, 2023)",
    "iPhone 16 Pro", "iPhone 17 Pro", "Google Pixel 10", "PlayStation 5 Pro", "Samsung Galaxy Z Fold7",
    "Ricoh GR IV", "Fujifilm X100VI", "Canon EOS R5 Mark II", "Nikon Z6III",
    *(f"{country} Pavilion of Expo 2025" for country in PAVILIONS),
)


if __name__ == "__main__":
    dated = json.loads(EVIDENCE.read_text(encoding="utf-8")) if EVIDENCE.exists() else {"targets": {}}
    scopes = (name for target, record in dated["targets"].items() for name in record.get("categories", [target]))
    collect(tuple(dict.fromkeys((*CATEGORIES, *scopes))), OUTPUT, include_media=True)
