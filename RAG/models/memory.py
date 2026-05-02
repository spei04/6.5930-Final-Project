"""
DRAM memory models for RAG benchmarking.
Patterns mirror hwcomponents/notebooks/2_making_models.ipynb.

Per-bit constants are derived from a 16 Gb reference die (industry standard):
    area_per_bit  = die_area_mm²  × 1e-6  / 16e9   (m²/bit)
    leak_per_bit  = refresh_power_W        / 16e9   (W/bit)

Sources: JEDEC spec, industry datasheets — see rag_benchmark.ipynb parameter table.
"""

import math
from hwcomponents import ComponentModel, action


def _sqrt(target, scalefrom):
    return math.sqrt(target / scalefrom)

def _linear(target, scalefrom):
    return target / scalefrom


# class LPDDR4(ComponentModel):
#     """
#     16 nm reference node (Samsung/SK Hynix 1x nm class).
#     8 pJ/bit read/write, no latency model (bandwidth-unlimited baseline).

#     16 Gb die:  area = 68.34 mm²  (0.234 Gb/mm²)
#                 leak = 4.40 mW    (VDD2=1.1 V × IDD6=4.0 mA)  → 0.275 pW/bit
#     """
#     component_name = ["LPDDR4", "lpddr4", "DRAM", "dram"]
#     priority_0_to_100 = 30

#     # 68.34 mm² / 16e9 bits = 4.271e-15 m²/bit
#     # 4.40e-3 W  / 16e9 bits = 2.750e-13 W/bit
#     def __init__(self, n_bits: int, tech_node: float = 16e-9):
#         super().__init__(area=4.271e-15 * n_bits, leak_power=2.750e-13 * n_bits)
#         self.scale("tech_node", tech_node, 16e-9,
#                    area_scale_function=_linear,
#                    leak_power_scale_function=_sqrt)
#         self.width = 1

#     @action(bits_per_action="width")
#     def read(self) -> float:
#         """
#         Returns the energy to read data from the DRAM.

#         Parameters
#         ----------
#         bits_per_action : int
#             The number of bits to read.

#         Returns
#         -------
#         float
#             The energy to read the data in Joules.
#         """
#         # Energy: 8 pJ/bit — industry-standard for LPDDR4
#         #   Ref: JEDEC JESD209-4C; Micron LPDDR4 power characterization (TN-LP-12)
#         # Latency: LPDDR4-3200 spec → 3200 Mbps per pin → 1 / 3.2e9 s/bit
#         #   Ref: JEDEC JESD209-4C Table 26 (max data rate 3200 MT/s)
#         return 8e-12, 1 / 3.2e9

#     @action(bits_per_action="width")
#     def write(self) -> tuple[float, float]:
#         """
#         Returns the energy to write data to the DRAM.

#         Parameters
#         ----------
#         bits_per_action : int
#             The number of bits to write.

#         Returns
#         -------
#         float
#             The energy to write the data in Joules.
#         """        
#         # Energy: 8 pJ/bit — industry-standard for LPDDR4
#         #   Ref: JEDEC JESD209-4C; Micron LPDDR4 power characterization (TN-LP-12)
#         # Latency: LPDDR4-3200 spec → 3200 Mbps per pin → 1 / 3.2e9 s/bit
#         #   Ref: JEDEC JESD209-4C Table 26 (max data rate 3200 MT/s)    
#         return 8e-12, 1 / 3.2e9

class LPDDR4(ComponentModel):
    """
    10 nm reference node (Samsung 1α/1z nm class).
    8.0 pJ/bit read/write, 50 MB/s per-pin.

    16 Gb die:  area = 68.34 mm²  (0.234 Gb/mm²)
                leak = 4.4 mW    (VDD2=1.1 V × IDD6=4.0 mA) / 16Gb →  0.275 pW/bit
    """
    component_name = ["LPDDR4", "lpddr4"]
    priority_0_to_100 = 30

    # 68.34 mm² / 16e9 bits = 4.271e-15 m²/bit
    # 4.4e-3 W  / 16e9 bits = 2.750e-13 W/bit
    def __init__(self, n_bits: int, tech_node: float = 10e-9):
        super().__init__(area=4.271e-15 * n_bits, leak_power=2.750e-13 * n_bits)
        self.scale("tech_node", tech_node, 10e-9,
                   area_scale_function=_linear,
                   energy_scale_function=_sqrt,
                   leak_power_scale_function=_sqrt)
        self.width = 1
        self.energy_per_bit  = 8e-12
        self.latency_per_bit = 1.0 / (50 * 1024 * 1024 * 8)

    @action(bits_per_action="width")
    def read(self):
        return self.energy_per_bit, self.latency_per_bit

    @action(bits_per_action="width")
    def write(self):
        return self.energy_per_bit, self.latency_per_bit
    

class LPDDR5X(ComponentModel):
    """
    10 nm reference node (Samsung 1α/1z nm class).
    5.0 pJ/bit read/write, 133.33 MB/s per-pin.

    16 Gb die:  area = 36.68 mm²  (0.436 Gb/mm²)
                leak = 0.84 mW    (VDD2=1.05 V × IDD6=0.8 mA) / 16Gb → 0.052 pW/bit
    """
    component_name = ["LPDDR5X", "lpddr5x"]
    priority_0_to_100 = 80

    # 36.68 mm² / 16e9 bits = 2.293e-15 m²/bit
    # 0.84e-3 W  / 16e9 bits = 5.250e-14 W/bit
    def __init__(self, n_bits: int, tech_node: float = 10e-9):
        super().__init__(area=2.293e-15 * n_bits, leak_power=5.250e-14 * n_bits)
        self.scale("tech_node", tech_node, 10e-9,
                   area_scale_function=_linear,
                   energy_scale_function=_sqrt,
                   leak_power_scale_function=_sqrt)
        self.width = 1
        self.energy_per_bit  = 5.0e-12
        self.latency_per_bit = 1.0 / (133.33 * 1024 * 1024 * 8)

    @action(bits_per_action="width")
    def read(self):
        return self.energy_per_bit, self.latency_per_bit

    @action(bits_per_action="width")
    def write(self):
        return self.energy_per_bit, self.latency_per_bit


class LPDDR6(ComponentModel):
    """
    7 nm reference node (projected EUV, JESD209-6).
    3.95 pJ/bit read/write, 225 MB/s per-pin.

    16 Gb die:  area = 30.00 mm²  (~0.533 Gb/mm²)
                leak = 0.67 mW    (VDD2=1.025 V × IDD6=0.65 mA) → 0.042 pW/bit
    """
    component_name = ["LPDDR6", "lpddr6"]
    priority_0_to_100 = 90

    # 30.00 mm² / 16e9 bits = 1.875e-15 m²/bit
    # 0.67e-3 W  / 16e9 bits = 4.188e-14 W/bit
    def __init__(self, n_bits: int, tech_node: float = 7e-9):
        super().__init__(area=1.875e-15 * n_bits, leak_power=4.188e-14 * n_bits)
        self.scale("tech_node", tech_node, 7e-9,
                   area_scale_function=_linear,
                   energy_scale_function=_sqrt,
                   leak_power_scale_function=_sqrt)
        self.width = 1
        self.energy_per_bit  = 3.95e-12
        self.latency_per_bit = 1.0 / (225.0 * 1024 * 1024 * 8)

    @action(bits_per_action="width")
    def read(self):
        return self.energy_per_bit, self.latency_per_bit

    @action(bits_per_action="width")
    def write(self):
        return self.energy_per_bit, self.latency_per_bit
