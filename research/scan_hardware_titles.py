from pathlib import Path

from research.scan_product_candidates import collect


OUTPUT = Path(__file__).resolve().with_name("commons_hardware_title_candidates.json")
QUERIES = (
    'intitle:"iPhone Air" -intitle:cropped',
    'intitle:"iPhone 17 Pro" -intitle:"Pro Max" -intitle:cropped',
    'intitle:"iPhone 17 Pro Max" -intitle:cropped',
    'intitle:"S25 Ultra" -intitle:cropped',
    'intitle:"Avata 2" -intitle:cropped',
    'intitle:"Quest 3S" -intitle:cropped',
    'intitle:"PlayStation 5 Pro"',
    'intitle:"PS5 Pro"',
    'intitle:"Canon EOS R5 Mark II" -intitle:cropped',
    'intitle:"Nikon Z6III"',
    'intitle:"Nikon Z6 III"',
    'intitle:"Mac mini" intitle:"M4"',
    'intitle:"Mac mini" intitle:"2024" -intitle:"M4"',
    '"Mac mini" intitle:"mini" incategory:"Mac mini"',
    'intitle:"Framework Desktop"',
    'intitle:"Framework Laptop 12"',
    'intitle:"Osmo Pocket 4"',
    'intitle:"Insta360 X5"',
)


if __name__ == "__main__":
    collect(QUERIES, OUTPUT, include_media=True, file_search=True)
