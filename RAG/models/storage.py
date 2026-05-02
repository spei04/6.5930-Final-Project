"""HDD secondary storage model for RAG retrieval stage."""

from hwcomponents import ComponentModel, action


class HardDisk(ComponentModel):
    """
    ~500 pJ/bit transfer energy, 200 MB/s throughput, 15 ms seek latency.
    Idle power ~5.7 W used as leak_power.
    """
    component_name = ["HardDisk", "harddisk", "hdd"]
    priority_0_to_100 = 50

    def __init__(self):
        super().__init__(area=0.0, leak_power=5.7)
        self.width           = 1
        self.energy_per_bit  = 500e-12
        self.latency_per_bit = 1.0 / (200 * 1024 * 1024 * 8)
        self.seek_latency    = 15e-3   # fixed per-access overhead

    @action(bits_per_action="width")
    def read(self):
        return self.energy_per_bit, self.latency_per_bit

    @action(bits_per_action="width")
    def write(self):
        return self.energy_per_bit, self.latency_per_bit
