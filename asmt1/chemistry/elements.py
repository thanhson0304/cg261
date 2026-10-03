import json
from pathlib import Path

elements_file = Path(__file__).resolve().parents[1] / "assets" / "elements.json"
fallback_covalent_radius_pm = 150


class element_table:
    def __init__(self):
        data = json.loads(elements_file.read_text())
        self.elements = data["elements"]
        self.by_symbol = {element["symbol"]: element for element in self.elements}
        self.by_number = {element["atomic_number"]: element for element in self.elements}
        self.symbols = [element["symbol"] for element in self.elements]
        self.labels = [f"{element['atomic_number']} {element['symbol']} {element['name']}" for element in self.elements]

    def color(self, symbol):
        hex_text = self.by_symbol[symbol]["cpk_color"]
        return [int(hex_text[start:start + 2], 16) / 255.0 for start in (1, 3, 5)]

    def covalent_radius(self, symbol):
        return self.by_symbol[symbol].get("covalent_radius_pm", fallback_covalent_radius_pm) / 100.0

    def atomic_weight(self, symbol):
        return self.by_symbol[symbol]["atomic_weight"]

    def electrons_per_shell(self, atomic_number):
        return self.by_number[atomic_number]["electrons_per_shell"]
