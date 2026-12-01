from pathlib import Path

from research.scan_product_candidates import collect


OUTPUT = Path(__file__).resolve().parent/"commons_vehicle_candidates.json"
CATEGORIES = (
    "Kia EV3","Hyundai Inster","Hyundai Ioniq 9","Renault 5 E-Tech Electric","Renault 4 E-Tech Electric",
    "Škoda Elroq","Cupra Terramar","Volvo ES90","Xiaomi SU7","Xiaomi YU7","BYD Sealion 7",
    "Ford Capri (2024)","Ford Explorer EV","Tesla Model Y (2025)","Kia Tasman","Audi Q6 e-tron",
    "Audi A6 e-tron","Hyundai Ioniq 5 N","Dacia Bigster","MG Cyberster","Polestar 4","Volvo EX90",
    "Zeekr 7X","Zeekr 007","Lotus Emeya","Volkswagen ID.7","BYD Atto 2","BYD Dolphin Surf",
    "Škoda Epiq","Volvo EX60","Leapmotor B10","MG S5 EV","Renault Rafale","Kia EV5","Peugeot e-3008",
    "Lynk & Co 02","Fiat Grande Panda","Honda e:Ny1","Cupra Tavascan","Polestar 3","BYD Seal 06 GT",
    "Kia PV5","Alpine A290","Alpine A390",
)


if __name__=="__main__":
    collect(CATEGORIES,OUTPUT,include_media=True)
