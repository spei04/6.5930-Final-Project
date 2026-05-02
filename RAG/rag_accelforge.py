"""
rag_accelforge.py — RAG pipeline modeled with AccelForge.

DRAM configs:
  - LPDDR4  (16 nm, 8 pJ/bit,  3200 Mbps/pin)
  - LPDDR5X (10 nm, 5 pJ/bit,  9600 Mbps/pin)
  - LPDDR6  ( 7 nm, 3.95 pJ/bit, 225 MB/s/pin)

Memory hierarchy: MainMemory (DRAM) → GlobalBuffer (SRAM) → MAC

Stages and their einsum signatures:
  MIPS:           "d, nd -> n"
  QK^T prefill:   "b h i d, b h j d -> b h i j"
  AV  prefill:    "b h i j, b h j d -> b h i d"
  Decode QK^T:    single-token query attending over KV cache
  Decode AV:      single-token weighted sum

NOTE: pip install accelforge
"""

import sys
from pathlib import Path
import textwrap
import matplotlib.pyplot as plt
import numpy as np

_project_root = Path(__file__).resolve().parent.parent
_accelforge_root = _project_root / "accelforge"
_hwcomponents_root = _project_root / "hwcomponents"

for p in [str(_hwcomponents_root), str(_project_root), str(_accelforge_root)]:
    if p not in sys.path:
        sys.path.insert(0, p)

import accelforge as af
from RAG.models.storage import HardDisk

# Workload parameters
B       = 1      # batch size
H       = 32     # Q heads
H_KV    = 4      # K,V heads (GQA)
D_HEAD  = 64     # per-head dimension
D_EMB   = 384    # sentence-transformer embedding dim (all-MiniLM-L6-v2)
N_DOCS  = 8      # documents in mock index
K       = 3      # top-k chunks retrieved
P       = 256    # prompt tokens
L       = 120    # avg tokens per chunk
T       = 100    # decode steps
J       = P + K * L   # full context length

BITS_PER_VALUE = 32        # float32
DIE_BITS       = 16 * 10**9  # 16 Gb reference die (matches memory.py)

# DRAM architecture parameters
DRAM_CONFIGS = {
    # MAC energy: Horowitz (2014) FP32 MAC = 4.6 pJ at 45nm (3.7 pJ multiply +
    #   0.9 pJ add). Scaled per Stillmaker & Baas (2017) ~0.7x per generation:
    #   28nm→4.6 pJ, 16nm→3.2 pJ, 7nm→2.2 pJ. 10nm interpolated log-linearly
    #   between 16nm and 7nm: 3.2 x (2.2/3.2)^0.57 ≈ 2.6 pJ.
    # SRAM energy: CACTI 7 (Balasubramonian et al. 2017) midpoint of reported ranges:
    #   16nm: 40–60 fJ/bit → 0.050 pJ/bit
    #   10nm: 25–40 fJ/bit → 0.033 pJ/bit
    #    7nm: 15–25 fJ/bit → 0.020 pJ/bit
    "LPDDR4":  {"energy_pj_bit": 8.00,  "bandwidth_bps": 3.2e9,  "tech_node": 16e-9,
                "sram_energy_pj_bit": 0.050,  # CACTI 7, 16 nm
                "mac_energy_pj_op":   3.20,   # Horowitz 2014 + Stillmaker & Baas, 16 nm
                "leak_power_w": 2.750e-13 * DIE_BITS,
                "area_m2":      4.271e-15 * DIE_BITS},
    "LPDDR5X": {"energy_pj_bit": 5.00,  "bandwidth_bps": 9.6e9,  "tech_node": 10e-9,
                "sram_energy_pj_bit": 0.033,  # CACTI 7, 10 nm
                "mac_energy_pj_op":   2.60,   # Horowitz 2014 + Stillmaker & Baas, 10 nm
                "leak_power_w": 5.250e-14 * DIE_BITS,
                "area_m2":      2.293e-15 * DIE_BITS},
    "LPDDR6":  {"energy_pj_bit": 3.95,  "bandwidth_bps": 14.4e9, "tech_node":  7e-9,
                "sram_energy_pj_bit": 0.020,  # CACTI 7, 7 nm
                "mac_energy_pj_op":   2.20,   # Horowitz 2014 + Stillmaker & Baas, 7 nm
                "leak_power_w": 4.188e-14 * DIE_BITS,
                "area_m2":      1.875e-15 * DIE_BITS},
}

# Accelerator bandwidth / throughput parameters
# Fixed independent of DRAM generation; energy per bit/op is in DRAM_CONFIGS above.
#   sram_bw_bps     : 1 Tb/s  — typical edge NPU (Apple Neural Engine, Qualcomm Hexagon)
#   mac_throughput  : 1 TOPS  — representative edge NPU peak throughput
ACCEL_CONFIG = {
    "sram_bw_bps":        1e12,   # 1 Tb/s on-chip
    "mac_throughput_ops": 1e12,   # 1 TOPS
}

def _arch_yaml(energy_pj_bit: float, bandwidth_bps: float,
               sram_energy_pj_bit: float,
               mac_energy_pj_op:   float,
               sram_bw_bps:        float = ACCEL_CONFIG["sram_bw_bps"],
               mac_throughput_ops: float = ACCEL_CONFIG["mac_throughput_ops"]) -> str:
    """Build AccelForge arch YAML for the DRAM → GlobalBuffer → MAC hierarchy."""
    e_dram  = energy_pj_bit      * 1e-12
    lt_dram = 1.0 / bandwidth_bps
    e_sram  = sram_energy_pj_bit * 1e-12
    lt_sram = 1.0 / sram_bw_bps
    e_mac   = mac_energy_pj_op   * 1e-12
    lt_mac  = 1.0 / mac_throughput_ops
    return textwrap.dedent(f"""\
        arch:
          nodes:
          - !Memory
            name: MainMemory
            size: inf
            leak_power: 0
            area: 0
            tensors: {{keep: ~Intermediates, may_keep: All}}
            actions:
            - {{name: read,  energy: {e_dram}, latency: {lt_dram}}}
            - {{name: write, energy: {e_dram}, latency: {lt_dram}}}

          - !Memory
            name: GlobalBuffer
            size: 1e9
            leak_power: 0
            area: 0
            tensors: {{keep: ~MainMemory, may_keep: All}}
            actions:
            - {{name: read,  energy: {e_sram}, latency: {lt_sram}}}
            - {{name: write, energy: {e_sram}, latency: {lt_sram}}}

          - !Compute
            name: MAC
            leak_power: 0
            area: 0
            actions:
            - {{name: compute, energy: {e_mac}, latency: {lt_mac}}}
        """)


# Stage workloads

def _mips_workload_yaml(D: int, N: int) -> str:
    """MIPS: Score[n] = Query[d] * Index[n, d]  ("d, nd -> n")"""
    return textwrap.dedent(f"""\
        workload:
          iteration_space_shape:
            d: 0 <= d < {D}
            n: 0 <= n < {N}
          bits_per_value: {{All: {BITS_PER_VALUE}}}
          einsums:
          - name: MIPS
            tensor_accesses:
            - {{name: Query, projection: [d]}}
            - {{name: Index, projection: [n, d]}}
            - {{name: Score, projection: [n], output: True}}
        """)


def _prefill_qk_workload_yaml(Hv, P: int, J: int, D: int) -> str:
    """QK^T prefill: A[h,p,j] = Q[h,p,d] * K[h,j,d]  (B=1 dropped)"""
    return textwrap.dedent(f"""\
        workload:
          iteration_space_shape:
            h: 0 <= h < {Hv}
            p: 0 <= p < {P}
            j: 0 <= j < {J}
            d: 0 <= d < {D}
          bits_per_value: {{All: {BITS_PER_VALUE}}}
          einsums:
          - name: QK
            tensor_accesses:
            - {{name: Q, projection: [h, p, d]}}
            - {{name: K, projection: [h, j, d]}}
            - {{name: A, projection: [h, p, j], output: True}}
        """)


def _prefill_av_workload_yaml(Hv, P: int, J: int, D: int) -> str:
    """AV prefill: O[h,p,d] = A[h,p,j] * V[h,j,d]  (B=1 dropped)"""
    return textwrap.dedent(f"""\
        workload:
          iteration_space_shape:
            h: 0 <= h < {Hv}
            p: 0 <= p < {P}
            j: 0 <= j < {J}
            d: 0 <= d < {D}
          bits_per_value: {{All: {BITS_PER_VALUE}}}
          einsums:
          - name: AV
            tensor_accesses:
            - {{name: A, projection: [h, p, j]}}
            - {{name: V, projection: [h, j, d]}}
            - {{name: O, projection: [h, p, d], output: True}}
        """)


def _decode_qk_workload_yaml(Hv, J_t: int, D: int) -> str:
    """Decode QK^T: Scores[h,jt] = Q_new[h,d] * K_cache[h,jt,d]  (B=1, i=1 dropped)"""
    return textwrap.dedent(f"""\
        workload:
          iteration_space_shape:
            h:  0 <= h  < {Hv}
            jt: 0 <= jt < {J_t}
            d:  0 <= d  < {D}
          bits_per_value: {{All: {BITS_PER_VALUE}}}
          einsums:
          - name: DecodeQK
            tensor_accesses:
            - {{name: Q_new,   projection: [h, d]}}
            - {{name: K_cache, projection: [h, jt, d]}}
            - {{name: Scores,  projection: [h, jt], output: True}}
        """)


def _decode_av_workload_yaml(Hv, J_t: int, D: int) -> str:
    """Decode AV: O[h,d] = Scores[h,jt] * V_cache[h,jt,d]  (B=1, i=1 dropped)"""
    return textwrap.dedent(f"""\
        workload:
          iteration_space_shape:
            h:  0 <= h  < {Hv}
            jt: 0 <= jt < {J_t}
            d:  0 <= d  < {D}
          bits_per_value: {{All: {BITS_PER_VALUE}}}
          einsums:
          - name: DecodeAV
            tensor_accesses:
            - {{name: Scores,  projection: [h, jt]}}
            - {{name: V_cache, projection: [h, jt, d]}}
            - {{name: O,       projection: [h, d], output: True}}
        """)


def _unfused_mapping_yaml(tensor_names: list[str], einsum_name: str,
                          rank_vars: list[str]) -> str:
    """Tile-1 unfused mapping: MainMemory → GlobalBuffer → MAC."""
    tensors_str = ", ".join(tensor_names)
    return (
        "mapping:\n"
        "  nodes:\n"
        f"  - !Storage\n    tensors: [{tensors_str}]\n    component: MainMemory\n"
        f"  - !Storage\n    tensors: [{tensors_str}]\n    component: GlobalBuffer\n"
        + "\n".join(
            f"  - !Temporal\n    rank_variable: {r}\n    tile_shape: 1"
            for r in rank_vars
        )
        + "\n"
        f"  - !Compute\n    einsum: {einsum_name}\n    component: MAC\n"
    )


def _evaluate(arch_yaml: str, workload_yaml: str, mapping_yaml: str, label: str,
              breakdown: bool = False):
    import tempfile, os
    with tempfile.NamedTemporaryFile(mode="w", suffix="_arch.yaml",     delete=False) as fa, \
         tempfile.NamedTemporaryFile(mode="w", suffix="_workload.yaml", delete=False) as fw, \
         tempfile.NamedTemporaryFile(mode="w", suffix="_mapping.yaml",  delete=False) as fm:
        fa.write(arch_yaml);      arch_path = fa.name
        fw.write(workload_yaml);  wl_path   = fw.name
        fm.write(mapping_yaml);   map_path  = fm.name
    try:
        spec   = af.Spec.from_yaml(arch_path, wl_path, map_path)
        result = spec.evaluate_mapping()
        # extract DRAM-only energy for the main tables
        raw         = result.energy(per_component=True, per_tensor=True, per_action=True)
        dram_energy = sum(v for k, v in raw.items() if k[0] == "MainMemory")
        if breakdown:
            return dram_energy, result.latency(), raw
        return dram_energy, result.latency()
    finally:
        os.unlink(arch_path)
        os.unlink(wl_path)
        os.unlink(map_path)


def run_rag_benchmark(
    D_embed:   int  = D_EMB,
    N_docs:    int  = N_DOCS,
    K:         int  = K,
    L:         int  = L,
    P:         int  = P,
    T:         int  = T,
    J:         int  = None,
    breakdown: bool = False,
):
    """Evaluate all RAG stages across LPDDR4/5X/6 using AccelForge."""
    if J is None:
        J = P + K * L

    # mid-step context length for decode approximation
    J_t = J + T // 2

    print(f"\n  [AccelForge params]  D_embed={D_embed}  N_docs={N_docs}  "
          f"K={K}  L≈{L}  P={P}  J={J}  T={T}  J_t(mid)={J_t}")

    stages = {
        "MIPS search": (
            _mips_workload_yaml(D_embed, N_docs),
            _unfused_mapping_yaml(["Query", "Index", "Score"], "MIPS", ["d", "n"]),
        ),
        "Prefill QK^T": (
            _prefill_qk_workload_yaml(H, P, J, D_HEAD),
            _unfused_mapping_yaml(["Q", "K", "A"], "QK", ["h", "p", "j", "d"]),
        ),
        "Prefill AV": (
            _prefill_av_workload_yaml(H, P, J, D_HEAD),
            _unfused_mapping_yaml(["A", "V", "O"], "AV", ["h", "p", "j", "d"]),
        ),
        "Decode QK^T (mid)": (
            _decode_qk_workload_yaml(H, J_t, D_HEAD),
            _unfused_mapping_yaml(["Q_new", "K_cache", "Scores"], "DecodeQK",
                                  ["h", "jt", "d"]),
        ),
        "Decode AV  (mid)": (
            _decode_av_workload_yaml(H, J_t, D_HEAD),
            _unfused_mapping_yaml(["Scores", "V_cache", "O"], "DecodeAV",
                                  ["h", "jt", "d"]),
        ),
    }

    dram_names = list(DRAM_CONFIGS.keys())
    results    = {d: {} for d in dram_names}
    breakdowns = {d: {} for d in dram_names}

    # HDD retrieval isn't an einsum — use HardDisk model directly
    hdd        = HardDisk()
    chunk_bits = K * L * H * D_HEAD * BITS_PER_VALUE
    hdd_r      = hdd.read(bits_per_action=chunk_bits)

    for dram_name, cfg in DRAM_CONFIGS.items():
        arch_yaml = _arch_yaml(cfg["energy_pj_bit"], cfg["bandwidth_bps"],
                               cfg["sram_energy_pj_bit"], cfg["mac_energy_pj_op"])
        for stage_name, (wl_yaml, map_yaml) in stages.items():
            if breakdown:
                energy, latency, bd = _evaluate(arch_yaml, wl_yaml, map_yaml,
                                                stage_name, breakdown=True)
                breakdowns[dram_name][stage_name] = bd
            else:
                energy, latency = _evaluate(arch_yaml, wl_yaml, map_yaml, stage_name)
            results[dram_name][stage_name] = (energy, latency)

        # disk read + DRAM write for staging
        dram_w_e = chunk_bits * cfg["energy_pj_bit"] * 1e-12
        dram_w_l = chunk_bits / cfg["bandwidth_bps"]
        results[dram_name]["HDD retrieval"] = (
            hdd_r.energy + dram_w_e,
            hdd.seek_latency + hdd_r.latency + dram_w_l,
        )

        # scale mid-step decode by T instead of running T separate evaluations
        dec_qk_e, dec_qk_l = results[dram_name]["Decode QK^T (mid)"]
        dec_av_e, dec_av_l = results[dram_name]["Decode AV  (mid)"]
        results[dram_name]["Decode KV-cache"] = (
            (dec_qk_e + dec_av_e) * T,
            (dec_qk_l + dec_av_l) * T,
        )

        total_e = sum(e for s, (e, _) in results[dram_name].items()
                      if s not in ("Decode QK^T (mid)", "Decode AV  (mid)"))
        total_l = sum(l for s, (_, l) in results[dram_name].items()
                      if s not in ("Decode QK^T (mid)", "Decode AV  (mid)"))
        results[dram_name]["TOTAL"] = (total_e, total_l)

    # print results
    print_stages = [
        "MIPS search",
        "HDD retrieval",
        "Prefill QK^T",
        "Prefill AV",
        "Decode KV-cache",
        "TOTAL",
    ]
    W = 16

    def _table(title, scale, fmt, idx):
        print(f"\n=== {title} ===")
        print(f'{"Stage":<25}' + "".join(f"{d:>{W}}" for d in dram_names))
        print("-" * (25 + W * len(dram_names)))
        for s in print_stages:
            row = f"{s:<25}"
            for d in dram_names:
                row += f"{results[d][s][idx] * scale:>{W}{fmt}}"
            print(row)

    _table("Energy (µJ)",  1e6, ".3f", 0)
    _table("Latency (ms)", 1e3, ".3f", 1)

    print(f'\n=== Area needed for 16 Gb die (mm²) ===')
    print(f'{"Model":<25}' + "".join(f"{d:>{W}}" for d in dram_names))
    print("-" * (25 + W * len(dram_names)))
    print(f'{"DRAM die area":<25}'
          + "".join(f'{DRAM_CONFIGS[d]["area_m2"] * 1e6:>{W}.4f}' for d in dram_names))

    print(f'\n=== Leak Power (mW) ===')
    print(f'{"Model":<25}' + "".join(f"{d:>{W}}" for d in dram_names))
    print("-" * (25 + W * len(dram_names)))
    print(f'{"Static leakage":<25}'
          + "".join(f'{DRAM_CONFIGS[d]["leak_power_w"] * 1e3:>{W}.4f}' for d in dram_names))

    print("\n=== Relative to LPDDR4 ===")
    base_e = results["LPDDR4"]["TOTAL"][0]
    base_l = results["LPDDR4"]["TOTAL"][1]
    base_a = DRAM_CONFIGS["LPDDR4"]["area_m2"]
    base_p = DRAM_CONFIGS["LPDDR4"]["leak_power_w"]
    for metric, vals in [
        ("Energy",     [results[d]["TOTAL"][0] / base_e for d in dram_names]),
        ("Latency",    [results[d]["TOTAL"][1] / base_l for d in dram_names]),
        ("Area",       [DRAM_CONFIGS[d]["area_m2"]      / base_a for d in dram_names]),
        ("Leak power", [DRAM_CONFIGS[d]["leak_power_w"] / base_p for d in dram_names]),
    ]:
        row = f"{metric:<20}"
        for v in vals:
            row += f"{v:>{W}.3f}x"
        print(row)

    e5x = results["LPDDR5X"]["TOTAL"][0];  e6 = results["LPDDR6"]["TOTAL"][0]
    l5x = results["LPDDR5X"]["TOTAL"][1];  l6 = results["LPDDR6"]["TOTAL"][1]
    a5x = DRAM_CONFIGS["LPDDR5X"]["area_m2"];   a6 = DRAM_CONFIGS["LPDDR6"]["area_m2"]
    p5x = DRAM_CONFIGS["LPDDR5X"]["leak_power_w"]; p6 = DRAM_CONFIGS["LPDDR6"]["leak_power_w"]
    print(f"\nLPDDR6 vs LPDDR5X:  {(1-e6/e5x)*100:.1f}% less energy,  "
          f"{(1-l6/l5x)*100:.1f}% less latency,  "
          f"{(1-a6/a5x)*100:.1f}% less area,  "
          f"{(1-p6/p5x)*100:.1f}% less leak power")

    if breakdown:
        components = [
            ("MainMemory",   "DRAM (MainMemory)"),
            ("GlobalBuffer", "SRAM (GlobalBuffer)"),
            ("MAC",          "MAC"),
        ]

        def _comp_total_uj(bd, comp_key, scale=1):
            """Sum energy for comp_key across all entries in a breakdown dict, in µJ."""
            return sum(v for k, v in bd.items() if k[0] == comp_key) * 1e6 * scale

        print(f"\n=== Per-component Energy Breakdown (µJ) ===")

        W = 16
        for comp_key, comp_label in components:
            print(f"  {comp_label}")
            print(f'    {"Stage":<25}' + "".join(f"{d:>{W}}" for d in dram_names))
            print("    " + "-" * (25 + W * len(dram_names)))

            for stage_label, bd_key in [
                ("MIPS search",    "MIPS search"),
                ("Prefill QK^T",   "Prefill QK^T"),
                ("Prefill AV",     "Prefill AV"),
            ]:
                row = f"    {stage_label:<25}"
                for dram_name in dram_names:
                    bd = breakdowns[dram_name].get(bd_key, {})
                    row += f"{_comp_total_uj(bd, comp_key):>{W}.3f}"
                print(row)

            # HDD retrieval: DRAM cost only; SRAM/MAC = 0
            row = f"    {'HDD retrieval':<25}"
            for dram_name in dram_names:
                val = results[dram_name]["HDD retrieval"][0] * 1e6 if comp_key == "MainMemory" else 0.0
                row += f"{val:>{W}.3f}"
            print(row)

            # Decode = (mid QK^T + mid AV) x T per component
            row = f"    {'Decode KV-cache':<25}"
            for dram_name in dram_names:
                bd_qk = breakdowns[dram_name].get("Decode QK^T (mid)", {})
                bd_av = breakdowns[dram_name].get("Decode AV  (mid)", {})
                val = _comp_total_uj(bd_qk, comp_key, T) + _comp_total_uj(bd_av, comp_key, T)
                row += f"{val:>{W}.3f}"
            print(row)
            print()

    return results, breakdowns


# Visualization

def plot_energy_bar_chart(results: dict, out_path: str = "RAG/experiment1/rag_accelforge_energy.png") -> None:
    """Grouped bar chart: stages on x-axis, one bar per DRAM type, log-scale y.

    results[dram_name][stage_name] = (energy_J, latency_s)
    """
    plot_stages = [
        "MIPS search",
        "HDD retrieval",
        "Prefill QK^T",
        "Prefill AV",
        "Decode KV-cache",
    ]
    dram_names = list(results.keys())
    n_stages   = len(plot_stages)
    n_drams    = len(dram_names)
    bar_width  = 0.22
    x          = np.arange(n_stages)

    colors = ["#4C72B0", "#DD8452", "#55A868"]

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, dram_name in enumerate(dram_names):
        energies = [
            results[dram_name].get(s, (0.0, 0.0))[0] * 1e6
            for s in plot_stages
        ]
        offsets = x + (i - n_drams / 2 + 0.5) * bar_width
        ax.bar(offsets, energies, width=bar_width, label=dram_name,
               color=colors[i], edgecolor="white", linewidth=0.5)

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_stages, rotation=15, ha="right")
    ax.set_ylabel("Energy (µJ, log scale)")
    ax.set_title("RAG Pipeline Stage Energy by DRAM Technology")
    ax.legend(title="DRAM", framealpha=0.9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"\n[plot] saved → {out_path}")
    plt.close(fig)


def plot_component_breakdown_accelforge(
    results: dict,
    breakdowns: dict,
    out_path: str = "RAG/experiment1/rag_accelforge_components.png",
) -> None:
    """1x3 stacked bar subplots (one per DRAM): DRAM/SRAM/MAC energy per stage."""
    dram_names  = list(results.keys())
    plot_stages = ["MIPS search", "HDD retrieval", "Prefill", "Decode KV-cache", "TOTAL"]
    short       = ["MIPS", "HDD", "Prefill", "Decode", "TOTAL"]
    dram_col    = "#4C72B0"
    sram_col    = "#DD8452"
    mac_col     = "#55A868"
    bar_w       = 0.22
    x           = np.arange(len(plot_stages))
    n_drams     = len(dram_names)

    def _comp(bd, key):
        return sum(v for k, v in bd.items() if k[0] == key) * 1e6

    def _stage_components(dram_name, stage):
        """Return (dram_µJ, sram_µJ, mac_µJ) for a display stage."""
        bd = breakdowns.get(dram_name, {})
        if stage == "MIPS search":
            raw = bd.get("MIPS search", {})
            return _comp(raw, "MainMemory"), _comp(raw, "GlobalBuffer"), _comp(raw, "MAC")
        if stage == "HDD retrieval":
            e = results[dram_name].get("HDD retrieval", (0,))[0] * 1e6
            return e, 0.0, 0.0
        if stage == "Prefill":
            qk = bd.get("Prefill QK^T", {}); av = bd.get("Prefill AV", {})
            return (_comp(qk,"MainMemory")+_comp(av,"MainMemory"),
                    _comp(qk,"GlobalBuffer")+_comp(av,"GlobalBuffer"),
                    _comp(qk,"MAC")+_comp(av,"MAC"))
        if stage == "Decode KV-cache":
            qk = bd.get("Decode QK^T (mid)", {}); av = bd.get("Decode AV  (mid)", {})
            return ((_comp(qk,"MainMemory")+_comp(av,"MainMemory"))*T,
                    (_comp(qk,"GlobalBuffer")+_comp(av,"GlobalBuffer"))*T,
                    (_comp(qk,"MAC")+_comp(av,"MAC"))*T)
        if stage == "TOTAL":
            dv, sv, mv = zip(*[_stage_components(dram_name, s)
                               for s in plot_stages if s != "TOTAL"])
            return sum(dv), sum(sv), sum(mv)
        return 0.0, 0.0, 0.0

    fig, axes = plt.subplots(1, n_drams, figsize=(14, 5), sharey=True)
    e_max = max(
        sum(_stage_components(d, s)) for d in dram_names for s in plot_stages
    )
    axes[0].set_ylim(0, e_max * 1.3)

    for col, (ax, dram_name) in enumerate(zip(axes, dram_names)):
        dv = np.array([_stage_components(dram_name, s)[0] for s in plot_stages])
        sv = np.array([_stage_components(dram_name, s)[1] for s in plot_stages])
        mv = np.array([_stage_components(dram_name, s)[2] for s in plot_stages])
        ax.bar(x, dv,    bar_w*2.5, color=dram_col, label="DRAM", edgecolor="white", linewidth=0.5)
        ax.bar(x, sv,    bar_w*2.5, bottom=dv,    color=sram_col, label="SRAM", edgecolor="white", linewidth=0.5)
        ax.bar(x, mv,    bar_w*2.5, bottom=dv+sv, color=mac_col,  label="MAC",  edgecolor="white", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(short, rotation=15, ha="right")
        ax.set_title(dram_name)
        if col == 0:
            ax.set_ylabel("Energy (µJ)")
            ax.legend(framealpha=0.9)
        else:
            plt.setp(ax.get_yticklabels(), visible=False)

    fig.suptitle("RAG Pipeline Stage Energy: DRAM / SRAM / MAC Breakdown")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\n[plot] saved → {out_path}")
    plt.close(fig)


def plot_energy_by_component_accelforge(
    results: dict,
    breakdowns: dict,
    out_path: str = "RAG/experiment1/rag_accelforge_energy_components.png",
) -> None:
    """Three subplots — one each for DRAM, SRAM, and MAC energy across stages and DRAM types."""
    dram_names  = list(results.keys())
    plot_stages = ["MIPS search", "HDD retrieval", "Prefill", "Decode KV-cache", "TOTAL"]
    short       = ["MIPS", "HDD", "Prefill", "Decode", "TOTAL"]
    colors      = ["#4C72B0", "#DD8452", "#55A868"]
    n_drams     = len(dram_names)
    bar_w       = 0.22
    x           = np.arange(len(plot_stages))

    def _comp(bd, key):
        return sum(v for k, v in bd.items() if k[0] == key) * 1e6

    def _stage_components(dram_name, stage):
        bd = breakdowns.get(dram_name, {})
        if stage == "MIPS search":
            raw = bd.get("MIPS search", {})
            return _comp(raw, "MainMemory"), _comp(raw, "GlobalBuffer"), _comp(raw, "MAC")
        if stage == "HDD retrieval":
            e = results[dram_name].get("HDD retrieval", (0,))[0] * 1e6
            return e, 0.0, 0.0
        if stage == "Prefill":
            qk = bd.get("Prefill QK^T", {}); av = bd.get("Prefill AV", {})
            return (_comp(qk, "MainMemory") + _comp(av, "MainMemory"),
                    _comp(qk, "GlobalBuffer") + _comp(av, "GlobalBuffer"),
                    _comp(qk, "MAC") + _comp(av, "MAC"))
        if stage == "Decode KV-cache":
            qk = bd.get("Decode QK^T (mid)", {}); av = bd.get("Decode AV  (mid)", {})
            return ((_comp(qk, "MainMemory") + _comp(av, "MainMemory")) * T,
                    (_comp(qk, "GlobalBuffer") + _comp(av, "GlobalBuffer")) * T,
                    (_comp(qk, "MAC") + _comp(av, "MAC")) * T)
        if stage == "TOTAL":
            vals = [_stage_components(dram_name, s) for s in plot_stages if s != "TOTAL"]
            dv, sv, mv = zip(*vals)
            return sum(dv), sum(sv), sum(mv)
        return 0.0, 0.0, 0.0

    components = [("DRAM Energy (µJ)", 0), ("SRAM Energy (µJ)", 1), ("MAC Energy (µJ)", 2)]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5),
                             gridspec_kw={"wspace": 0.3})

    for ax, (comp_label, cidx) in zip(axes, components):
        y_max = 0.0
        for i, (dram_name, color) in enumerate(zip(dram_names, colors)):
            vals = np.array([_stage_components(dram_name, s)[cidx] for s in plot_stages])
            offsets = x + (i - n_drams / 2 + 0.5) * bar_w
            ax.bar(offsets, vals, bar_w, label=dram_name, color=color,
                   edgecolor="white", linewidth=0.5)
            y_max = max(y_max, vals.max())
        ax.set_xticks(x)
        ax.set_xticklabels(short, rotation=15, ha="right")
        ax.set_ylabel(comp_label)
        ax.set_title(comp_label.split(" ")[0] + " Energy")
        ax.set_ylim(0, y_max * 1.3)
        ax.legend(title="DRAM", framealpha=0.9)

    fig.suptitle("RAG Pipeline Energy by Component: DRAM / SRAM / MAC")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\n[plot] saved → {out_path}")
    plt.close(fig)


def plot_latency_accelforge(
    results: dict,
    out_path: str = "RAG/experiment1/rag_accelforge_latency.png",
) -> None:
    """Grouped bar chart: latency per stage per DRAM type."""
    plot_stages = ["MIPS search", "HDD retrieval", "Prefill QK^T",
                   "Prefill AV", "Decode KV-cache", "TOTAL"]
    short       = ["MIPS", "HDD", "Pf QK", "Pf AV", "Decode", "TOTAL"]
    dram_names  = list(results.keys())
    colors      = ["#4C72B0", "#DD8452", "#55A868"]
    n_stages    = len(plot_stages)
    n_drams     = len(dram_names)
    bar_w       = 0.22
    x           = np.arange(n_stages)

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (dram_name, color) in enumerate(zip(dram_names, colors)):
        latencies = [results[dram_name].get(s, (0, 0))[1] * 1e3 for s in plot_stages]
        offsets = x + (i - n_drams / 2 + 0.5) * bar_w
        ax.bar(offsets, latencies, bar_w, label=dram_name, color=color,
               edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(short, rotation=15, ha="right")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("RAG Pipeline Stage Latency by DRAM Technology")
    ax.legend(title="DRAM", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"\n[plot] saved → {out_path}")
    plt.close(fig)


# Save results as CSV tables

def save_results_tables(
    results: dict,
    breakdowns: dict = None,
    out_prefix: str = "RAG/rag_accelforge",
) -> None:
    """Write energy, latency, and per-component CSV tables."""
    import csv
    dram_names   = list(results.keys())
    print_stages = ["MIPS search", "HDD retrieval", "Prefill QK^T", "Prefill AV",
                    "Decode KV-cache", "TOTAL"]

    # Energy (DRAM µJ)
    with open(f"{out_prefix}_energy.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Stage"] + [f"{d}_energy_uJ" for d in dram_names])
        for s in print_stages:
            w.writerow([s] + [f"{results[d].get(s, (0,0))[0]*1e6:.4f}" for d in dram_names])
    print(f"[table] saved → {out_prefix}_energy.csv")

    # Latency (ms)
    with open(f"{out_prefix}_latency.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Stage"] + [f"{d}_latency_ms" for d in dram_names])
        for s in print_stages:
            w.writerow([s] + [f"{results[d].get(s, (0,0))[1]*1e3:.4f}" for d in dram_names])
    print(f"[table] saved → {out_prefix}_latency.csv")

    # Per-component energy (DRAM / SRAM / MAC µJ)
    if breakdowns:
        def _comp(bd, key):
            return sum(v for k, v in bd.items() if k[0] == key) * 1e6

        display_stages = ["MIPS search", "HDD retrieval", "Prefill",
                          "Decode KV-cache", "TOTAL"]
        comp_keys = [("MainMemory", "DRAM"), ("GlobalBuffer", "SRAM"), ("MAC", "MAC")]

        with open(f"{out_prefix}_components.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Component", "Stage"] + [f"{d}_uJ" for d in dram_names])
            for comp_key, comp_label in comp_keys:
                for stage in display_stages:
                    row = [comp_label, stage]
                    for dram_name in dram_names:
                        bd = breakdowns.get(dram_name, {})
                        if stage == "MIPS search":
                            val = _comp(bd.get("MIPS search", {}), comp_key)
                        elif stage == "HDD retrieval":
                            val = (results[dram_name].get("HDD retrieval", (0,))[0] * 1e6
                                   if comp_key == "MainMemory" else 0.0)
                        elif stage == "Prefill":
                            val = (_comp(bd.get("Prefill QK^T", {}), comp_key)
                                   + _comp(bd.get("Prefill AV",  {}), comp_key))
                        elif stage == "Decode KV-cache":
                            val = ((_comp(bd.get("Decode QK^T (mid)", {}), comp_key)
                                    + _comp(bd.get("Decode AV  (mid)",  {}), comp_key)) * T)
                        elif stage == "TOTAL":
                            val = (
                                _comp(bd.get("MIPS search",      {}), comp_key)
                                + (results[dram_name].get("HDD retrieval", (0,))[0] * 1e6
                                   if comp_key == "MainMemory" else 0.0)
                                + _comp(bd.get("Prefill QK^T", {}), comp_key)
                                + _comp(bd.get("Prefill AV",  {}), comp_key)
                                + ((_comp(bd.get("Decode QK^T (mid)", {}), comp_key)
                                    + _comp(bd.get("Decode AV  (mid)",  {}), comp_key)) * T)
                            )
                        row.append(f"{val:.4f}")
                    w.writerow(row)
        print(f"[table] saved → {out_prefix}_components.csv")

if __name__ == "__main__":
    results, breakdowns = run_rag_benchmark(breakdown=True)
    plot_energy_bar_chart(results)
    plot_component_breakdown_accelforge(results, breakdowns)
    plot_energy_by_component_accelforge(results, breakdowns)
    plot_latency_accelforge(results)
    save_results_tables(results, breakdowns)
