"""
rag_flash_attention.py — FlashAttention-inspired fused attention for RAG.

Same pipeline as rag_accelforge.py but with operator fusion for attention stages
(Dao et al., 2022, arxiv:2205.14135). Fusion keeps intermediates (A in prefill,
Scores in decode) in GlobalBuffer instead of writing them to DRAM.

A fits without tiling for our workload (H=32, P~256, J~616, D=64); real
sequences (N>=4096) would need actual tiling.

MIPS/HDD have no intermediate, so fused == unfused for those stages.
"""

import sys
from pathlib import Path
import textwrap
import matplotlib.pyplot as plt
import numpy as np

_project_root      = Path(__file__).resolve().parent.parent
_accelforge_root   = _project_root / "accelforge"
_hwcomponents_root = _project_root / "hwcomponents"

for p in [str(_hwcomponents_root), str(_project_root), str(_accelforge_root)]:
    if p not in sys.path:
        sys.path.insert(0, p)

import accelforge as af
from RAG.models.storage import HardDisk

# Workload parameters
H       = 32     # Q heads (TinyLlama)
H_KV    = 4      # K,V heads (GQA)
D_HEAD  = 64     # per-head dimension
D_EMB   = 384    # sentence-transformer embedding dim
N_DOCS  = 8
K       = 3
P       = 256
L       = 120
T       = 100
J       = P + K * L

BITS_PER_VALUE = 32
DIE_BITS       = 16 * 10**9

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
# Energy per bit/op is co-evolved with SoC node (stored in DRAM_CONFIGS above).
ACCEL_CONFIG = {
    "sram_bw_bps":        1e12,   # 1 Tb/s on-chip
    "mac_throughput_ops": 1e12,   # 1 TOPS
}

def _arch_yaml(energy_pj_bit: float, bandwidth_bps: float,
               sram_energy_pj_bit: float,
               mac_energy_pj_op:   float,
               sram_bw_bps:        float = ACCEL_CONFIG["sram_bw_bps"],
               mac_throughput_ops: float = ACCEL_CONFIG["mac_throughput_ops"]) -> str:
    """Build AccelForge arch YAML. ~Intermediates on MainMemory keeps A/Scores off DRAM."""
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


def _mips_workload_yaml(D: int, N: int) -> str:
    """MIPS: Score[n] = Query[d] * Index[n, d]"""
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


def _prefill_qk_workload_yaml(Hv: int, P: int, J: int, D: int) -> str:
    """QK^T prefill: A[h,p,j] = Q[h,p,d] * K[h,j,d]"""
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


def _prefill_av_workload_yaml(Hv: int, P: int, J: int, D: int) -> str:
    """AV prefill: O[h,p,d] = A[h,p,j] * V[h,j,d]"""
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


def _fused_prefill_workload_yaml(Hv: int, P: int, J: int, D: int) -> str:
    """Fused QK+AV prefill: A is intermediate — produced by QK, consumed by AV, never hits DRAM."""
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
          - name: AV
            tensor_accesses:
            - {{name: A, projection: [h, p, j]}}
            - {{name: V, projection: [h, j, d]}}
            - {{name: O, projection: [h, p, d], output: True}}
        """)


def _decode_qk_workload_yaml(Hv: int, J_t: int, D: int) -> str:
    """Decode QK^T: Scores[h,jt] = Q_new[h,d] * K_cache[h,jt,d]"""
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


def _decode_av_workload_yaml(Hv: int, J_t: int, D: int) -> str:
    """Decode AV: O[h,d] = Scores[h,jt] * V_cache[h,jt,d]"""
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


def _fused_decode_workload_yaml(Hv: int, J_t: int, D: int) -> str:
    """Fused decode: Scores stays in GlobalBuffer, same idea as fused prefill."""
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
          - name: DecodeAV
            tensor_accesses:
            - {{name: Scores,  projection: [h, jt]}}
            - {{name: V_cache, projection: [h, jt, d]}}
            - {{name: O,       projection: [h, d], output: True}}
        """)


def _unfused_mapping_yaml(tensor_names: list, einsum_name: str,
                          rank_vars: list) -> str:
    """Tile-1 unfused mapping: all tensors stored in both DRAM and SRAM."""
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

def _flash_prefill_mapping_yaml() -> str:
    """Fused prefill mapping: A excluded from MainMemory, stays in GlobalBuffer."""
    return textwrap.dedent("""\
        mapping:
          nodes:
          - !Storage
            tensors: [Q, K, V, O]
            component: MainMemory
          - !Storage
            tensors: [Q, K, A, V, O]
            component: GlobalBuffer
          - !Temporal
            rank_variable: h
            tile_shape: 1
          - !Temporal
            rank_variable: p
            tile_shape: 1
          - !Temporal
            rank_variable: j
            tile_shape: 1
          - !Temporal
            rank_variable: d
            tile_shape: 1
          - !Compute
            einsum: QK
            component: MAC
          - !Compute
            einsum: AV
            component: MAC
        """)


def _flash_decode_mapping_yaml() -> str:
    """Fused decode mapping: Scores excluded from DRAM, stays in GlobalBuffer."""
    return textwrap.dedent("""\
        mapping:
          nodes:
          - !Storage
            tensors: [Q_new, K_cache, V_cache, O]
            component: MainMemory
          - !Storage
            tensors: [Q_new, K_cache, Scores, V_cache, O]
            component: GlobalBuffer
          - !Temporal
            rank_variable: h
            tile_shape: 1
          - !Temporal
            rank_variable: jt
            tile_shape: 1
          - !Temporal
            rank_variable: d
            tile_shape: 1
          - !Compute
            einsum: DecodeQK
            component: MAC
          - !Compute
            einsum: DecodeAV
            component: MAC
        """)


# Evaluate

def _evaluate(arch_yaml: str, workload_yaml: str, mapping_yaml: str,
              breakdown: bool = False):
    """Returns (dram_energy_J, latency_s) or (dram_energy_J, latency_s, raw_dict)."""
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
        raw         = result.energy(per_component=True, per_tensor=True, per_action=True)
        dram_energy = sum(v for k, v in raw.items() if k[0] == "MainMemory")
        if breakdown:
            return dram_energy, result.latency(), raw
        return dram_energy, result.latency()
    finally:
        os.unlink(arch_path)
        os.unlink(wl_path)
        os.unlink(map_path)


def _evaluate_components(arch_yaml: str, workload_yaml: str, mapping_yaml: str):
    """Returns (dram_e_J, sram_e_J, mac_e_J, latency_s) for one AccelForge eval."""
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
        raw    = result.energy(per_component=True, per_tensor=True, per_action=True)
        dram_e = sum(v for k, v in raw.items() if k[0] == "MainMemory")
        sram_e = sum(v for k, v in raw.items() if k[0] == "GlobalBuffer")
        mac_e  = sum(v for k, v in raw.items() if k[0] == "MAC")
        return dram_e, sram_e, mac_e, result.latency()
    finally:
        os.unlink(arch_path)
        os.unlink(wl_path)
        os.unlink(map_path)


def run_flash_benchmark(
    D_embed: int = D_EMB,
    N_docs:  int = N_DOCS,
    K:       int = K,
    L:       int = L,
    P:       int = P,
    T:       int = T,
    J:       int = None,
):
    """Run unfused and fused mapping strategies for each DRAM type, printing side-by-side tables."""
    if J is None:
        J = P + K * L
    J_t = J + T // 2

    print(f"\n  [Flash params]  D_embed={D_embed}  N_docs={N_docs}  "
          f"K={K}  L≈{L}  P={P}  J={J}  T={T}  J_t(mid)={J_t}")

    # check whether A fits in GlobalBuffer without tiling
    a_bits = H * P * J * BITS_PER_VALUE
    gb_bits = 1e9
    fits = a_bits <= gb_bits
    print(f"  Attention matrix A: {a_bits/1e6:.1f} Mb  "
          f"({'fits in' if fits else 'EXCEEDS'} GlobalBuffer {gb_bits/1e6:.0f} Mb — "
          f"{'no tiling needed' if fits else 'tiling required for real implementation'})")

    dram_names = list(DRAM_CONFIGS.keys())
    mappings   = ("unfused", "fused")
    results    = {m: {d: {} for d in dram_names} for m in mappings}

    hdd        = HardDisk()
    chunk_bits = K * L * H * D_HEAD * BITS_PER_VALUE
    hdd_r      = hdd.read(bits_per_action=chunk_bits)

    # 4-tuple layout: (dram_e_J, sram_e_J, mac_e_J, latency_s)
    for dram_name, cfg in DRAM_CONFIGS.items():
        arch = _arch_yaml(cfg["energy_pj_bit"], cfg["bandwidth_bps"],
                          cfg["sram_energy_pj_bit"], cfg["mac_energy_pj_op"])

        # MIPS and HDD have no intermediate — fused == unfused
        mips_wl    = _mips_workload_yaml(D_embed, N_docs)
        mips_entry = _evaluate_components(
            arch, mips_wl,
            _unfused_mapping_yaml(["Query", "Index", "Score"], "MIPS", ["d", "n"]))
        results["unfused"][dram_name]["MIPS search"] = mips_entry
        results["fused"][dram_name]["MIPS search"]   = mips_entry

        dram_w_e  = chunk_bits * cfg["energy_pj_bit"] * 1e-12
        dram_w_l  = chunk_bits / cfg["bandwidth_bps"]
        hdd_entry = (hdd_r.energy + dram_w_e, 0.0, 0.0,
                     hdd.seek_latency + hdd_r.latency + dram_w_l)
        results["unfused"][dram_name]["HDD retrieval"] = hdd_entry
        results["fused"][dram_name]["HDD retrieval"]   = hdd_entry

        # Prefill unfused: two separate Spec calls (A goes to DRAM between them)
        qk_wl   = _prefill_qk_workload_yaml(H, P, J, D_HEAD)
        av_wl   = _prefill_av_workload_yaml(H, P, J, D_HEAD)
        rank_4d = ["h", "p", "j", "d"]

        qk_d, qk_s, qk_m, qk_l = _evaluate_components(arch, qk_wl,
            _unfused_mapping_yaml(["Q", "K", "A"], "QK", rank_4d))
        av_d, av_s, av_m, av_l = _evaluate_components(arch, av_wl,
            _unfused_mapping_yaml(["A", "V", "O"], "AV", rank_4d))
        results["unfused"][dram_name]["Prefill"] = (
            qk_d+av_d, qk_s+av_s, qk_m+av_m, qk_l+av_l)

        # Prefill fused: single Spec, A stays in GlobalBuffer
        results["fused"][dram_name]["Prefill"] = _evaluate_components(
            arch,
            _fused_prefill_workload_yaml(H, P, J, D_HEAD),
            _flash_prefill_mapping_yaml())

        # Decode unfused: Scores hits DRAM between the two evals
        dqk_wl  = _decode_qk_workload_yaml(H, J_t, D_HEAD)
        dav_wl  = _decode_av_workload_yaml(H, J_t, D_HEAD)
        rank_3d = ["h", "jt", "d"]

        dqk_d, dqk_s, dqk_m, dqk_l = _evaluate_components(arch, dqk_wl,
            _unfused_mapping_yaml(["Q_new", "K_cache", "Scores"], "DecodeQK", rank_3d))
        dav_d, dav_s, dav_m, dav_l = _evaluate_components(arch, dav_wl,
            _unfused_mapping_yaml(["Scores", "V_cache", "O"], "DecodeAV", rank_3d))

        # Decode fused: Scores stays in GlobalBuffer
        fus_d, fus_s, fus_m, fus_l = _evaluate_components(
            arch,
            _fused_decode_workload_yaml(H, J_t, D_HEAD),
            _flash_decode_mapping_yaml())

        # scale mid-step x T for both strategies
        results["unfused"][dram_name]["Decode KV-cache"] = (
            (dqk_d+dav_d)*T, (dqk_s+dav_s)*T, (dqk_m+dav_m)*T, (dqk_l+dav_l)*T)
        results["fused"][dram_name]["Decode KV-cache"] = (
            fus_d*T, fus_s*T, fus_m*T, fus_l*T)

        for m in mappings:
            r = results[m][dram_name]
            r["TOTAL"] = tuple(sum(t[i] for t in r.values()) for i in range(4))

    print_stages = ["MIPS search", "HDD retrieval", "Prefill",
                    "Decode KV-cache", "TOTAL"]
    W = 16

    for dram_name in dram_names:
        print(f"\n{'═'*75}")
        print(f"  {dram_name}  ({DRAM_CONFIGS[dram_name]['energy_pj_bit']} pJ/bit)")
        print(f"{'═'*75}")

        # Energy by component: Unfused vs Fused
        for comp_label, cidx in [("DRAM", 0), ("SRAM", 1), ("MAC", 2)]:
            print(f"\n  Energy — {comp_label} (µJ)  {'Unfused':>{W}}{'Fused':>{W}}"
                  f"{'Reduction':>{W}}{'Savings (µJ)':>{W}}")
            print("  " + "-" * (22 + W * 4))
            for s in print_stages:
                e_u = results["unfused"][dram_name][s][cidx] * 1e6
                e_f = results["fused"][dram_name][s][cidx]   * 1e6
                ratio   = e_u / e_f if e_f > 0 else float("nan")
                savings = e_u - e_f
                print(f"  {s:<22}{e_u:>{W}.3f}{e_f:>{W}.3f}"
                      f"{ratio:>{W-1}.1f}x{savings:>{W}.3f}")

        # Latency: Unfused vs Fused (index 3)
        print(f"\n  {'Stage':<22}"
              f"{'Unfused (ms)':>{W}}{'Fused (ms)':>{W}}"
              f"{'Speedup':>{W}}{'Saved (ms)':>{W}}")
        print("  " + "-" * (22 + W * 4))
        for s in print_stages:
            l_u = results["unfused"][dram_name][s][3] * 1e3
            l_f = results["fused"][dram_name][s][3]   * 1e3
            ratio   = l_u / l_f     if l_f > 0 else float("nan")
            savings = l_u - l_f
            print(f"  {s:<22}{l_u:>{W}.3f}{l_f:>{W}.3f}"
                  f"{ratio:>{W-1}.1f}x{savings:>{W}.3f}")

    # cross-DRAM comparison
    W2 = 13
    print(f"\n{'═'*75}")
    print("  Cross-DRAM comparison: Unfused vs Fused (FlashAttention)")
    print(f"{'═'*75}")

    for metric, idx, scale, unit in [("Energy DRAM", 0, 1e6, "µJ"),
                                      ("Energy SRAM", 1, 1e6, "µJ"),
                                      ("Energy MAC",  2, 1e6, "µJ"),
                                      ("Latency",     3, 1e3, "ms")]:
        print(f"\n=== {metric} ({unit}) ===")
        header = f"{'Stage':<22}"
        for d in dram_names:
            header += f"{'Unfused':>{W2}}{'Fused':>{W2}}"
        print(header)
        print("-" * (22 + W2 * 2 * len(dram_names)))
        for s in print_stages:
            row = f"{s:<22}"
            for d in dram_names:
                v_u = results["unfused"][d][s][idx] * scale
                v_f = results["fused"][d][s][idx]   * scale
                row += f"{v_u:>{W2}.3f}{v_f:>{W2}.3f}"
            print(row)

        # fusion speedup row
        row = f"{'  Fused speedup':<22}"
        for d in dram_names:
            v_u = results["unfused"][d]["TOTAL"][idx] * scale
            v_f = results["fused"][d]["TOTAL"][idx]   * scale
            ratio = v_u / v_f if v_f > 0 else float("nan")
            row += f"{'':>{W2}}{ratio:>{W2}.1f}x"
        print(row)

    # relative to LPDDR4
    print(f"\n{'─'*75}")
    print("  TOTAL — relative to LPDDR4")
    print(f"{'─'*75}")
    header = f"{'Metric/Mapping':<22}"
    for d in dram_names:
        header += f"{d:>{W2*2}}"
    print(header)
    print("-" * (22 + W2 * 2 * len(dram_names)))

    for label, mkey, idx in [("DRAM E Unfused",  "unfused", 0),
                               ("DRAM E Fused",    "fused",   0),
                               ("SRAM E Unfused",  "unfused", 1),
                               ("SRAM E Fused",    "fused",   1),
                               ("MAC  E Unfused",  "unfused", 2),
                               ("MAC  E Fused",    "fused",   2),
                               ("Latency Unfused", "unfused", 3),
                               ("Latency Fused",   "fused",   3)]:
        base = results[mkey]["LPDDR4"]["TOTAL"][idx]
        row  = f"{label:<22}"
        for d in dram_names:
            v = results[mkey][d]["TOTAL"][idx] / base if base > 0 else float("nan")
            row += f"{v:>{W2}.3f}x{'':>{W2-1}}"
        print(row)

    return results


def _stage_bytes(H, P, J, J_t, D_head, D_emb, N, T):
    """Analytical unique-element DRAM byte counts per stage, unfused and fused."""
    B = BITS_PER_VALUE // 8

    # MIPS has no intermediate — fused == unfused
    mips_bytes = (D_emb + N * D_emb + N) * B
    mips = dict(
        flops      = 2 * D_emb * N,
        bytes_unf  = mips_bytes,
        bytes_fus  = mips_bytes,
        int_name   = None,
        int_bytes  = 0,
    )

    # Prefill QK+AV
    # Unfused: QK reads Q[H,P,D] + K[H,J,D], writes A[H,P,J];
    #          AV reads A[H,P,J] + V[H,J,D], writes O[H,P,D]
    # Fused:   Q+K+V+O only (A stays on-chip)
    A_bytes = H * P * J * B
    pf_unf  = (H*P*D_head + H*J*D_head + H*P*J) * B  # QK unique
    pf_unf += (H*P*J + H*J*D_head + H*P*D_head) * B  # AV unique
    pf_fus  = (H*P*D_head + H*J*D_head           # Q + K
             + H*J*D_head + H*P*D_head) * B       # V + O
    prefill = dict(
        flops      = 4 * H * P * J * D_head,
        bytes_unf  = pf_unf,
        bytes_fus  = pf_fus,
        int_name   = f"A  [{H}x{P}x{J}]",
        int_bytes  = 2 * A_bytes,                 # write + read round-trip
    )

    # Decode QK+AV (mid-step approx, xT steps)
    # Unfused per step: QK writes Scores[H,Jt]; AV reads it back
    # Fused per step:   Q_new+K_cache+V_cache+O only (Scores stays on-chip)
    Sc_bytes = H * J_t * B
    dec_unf  = (H*D_head + H*J_t*D_head + H*J_t) * B  # QK
    dec_unf += (H*J_t + H*J_t*D_head + H*D_head) * B  # AV
    dec_fus  = (H*D_head + H*J_t*D_head
              + H*J_t*D_head + H*D_head) * B
    decode = dict(
        flops      = 4 * H * J_t * D_head * T,
        bytes_unf  = dec_unf * T,
        bytes_fus  = dec_fus * T,
        int_name   = f"Scores  [{H}x{J_t}] x{T}",
        int_bytes  = 2 * Sc_bytes * T,
    )

    return {"MIPS search": mips, "Prefill": prefill, "Decode KV-cache": decode}


# Roofline analysis

def run_roofline_analysis(P=P, J=None, T=T, K=K, L=L,
                          H=H, D_head=D_HEAD, D_emb=D_EMB, N_docs=N_DOCS):
    """Compute arithmetic intensity per stage and compare against DRAM ridge points."""
    if J is None:
        J = P + K * L
    J_t = J + T // 2

    stages = _stage_bytes(H, P, J, J_t, D_head, D_emb, N_docs, T)

    # ridge point = MAC throughput / DRAM bandwidth (FLOPs/byte)
    mac_tops = ACCEL_CONFIG["mac_throughput_ops"]
    ridges = {}
    for name, cfg in DRAM_CONFIGS.items():
        bw_Bps = cfg["bandwidth_bps"] / 8
        ridges[name] = mac_tops / bw_Bps

    print(f"\n{'═'*80}")
    print("  Roofline Analysis — Arithmetic Intensity vs Ridge Point")
    print(f"  (MAC = {mac_tops/1e12:.0f} TOPS,  DRAM BW from JEDEC specs)")
    print(f"{'═'*80}")

    print("\n  Ridge points (MAC_TOPS / DRAM_BW  →  compute-bound threshold):")
    for name, r in ridges.items():
        bw = DRAM_CONFIGS[name]["bandwidth_bps"] / 8e9
        print(f"    {name:<10}: {r:>7,.0f} FLOPs/byte  (BW = {bw:.1f} GB/s)")

    W = 12
    print(f"\n  {'Stage':<20} {'FLOPs':>{W}} {'Bytes(unf)':>{W}} {'AI(unf)':>{W}}"
          f" {'Bytes(fus)':>{W}} {'AI(fus)':>{W}}  Bound")
    print("  " + "─" * (20 + (W+1)*5 + 6))

    min_ridge = min(ridges.values())
    for stage, d in stages.items():
        ai_u = d["flops"] / d["bytes_unf"] if d["bytes_unf"] else 0
        ai_f = d["flops"] / d["bytes_fus"] if d["bytes_fus"] else 0
        bound = "DRAM-bound" if ai_u < min_ridge else "compute-bound"
        print(f"  {stage:<20} {d['flops']:>{W}.2e} {d['bytes_unf']:>{W}.2e}"
              f" {ai_u:>{W}.1f} {d['bytes_fus']:>{W}.2e} {ai_f:>{W}.1f}"
              f"  {bound}")

    print(f"\n  All einsums: AI << {min_ridge:.0f} FLOPs/byte → DRAM memory-bound.")
    print("  Fusion reduces DRAM bytes → directly lowers energy and latency.")
    print("  On-chip compute and SRAM costs are secondary.")

    return ridges, stages


# Per-einsum fusion contribution

def run_fusion_cascade(P=P, J=None, T=T, K=K, L=L,
                       H=H, D_head=D_HEAD, D_emb=D_EMB, N_docs=N_DOCS):
    """Tabulate DRAM traffic savings from fusing each intermediate in the RAG cascade.
    Prefill saves most (A is large); decode saves less (Scores is small)."""
    if J is None:
        J = P + K * L
    J_t = J + T // 2

    stages = _stage_bytes(H, P, J, J_t, D_head, D_emb, N_docs, T)
    total_unf = sum(d["bytes_unf"] for d in stages.values())
    total_sav = sum(d["int_bytes"] for d in stages.values())

    print(f"\n{'═'*80}")
    print("  Per-Einsum Fusion Contribution")
    print(f"  (analytical unique-element DRAM model, {BITS_PER_VALUE}-bit values)")
    print(f"{'═'*80}")

    W = 14
    print(f"\n  {'Stage':<20} {'Intermediate':^28} {'Int. bytes':>{W}}"
          f" {'% of stage':>{W}} {'% of total':>{W}}")
    print("  " + "─" * (20 + 28 + W*3 + 3))

    for stage, d in stages.items():
        int_name  = d["int_name"] if d["int_name"] else "—"
        int_bytes = d["int_bytes"]
        pct_stage = 100 * int_bytes / d["bytes_unf"] if d["bytes_unf"] else 0
        pct_total = 100 * int_bytes / total_unf       if total_unf       else 0
        print(f"  {stage:<20} {int_name:^28} {int_bytes:>{W}.2e}"
              f" {pct_stage:>{W}.1f}% {pct_total:>{W}.1f}%")

    print(f"\n  Total unfused DRAM: {total_unf:.2e} bytes")
    print(f"  Total fuseable savings: {total_sav:.2e} bytes  "
          f"({100*total_sav/total_unf:.1f}% of unfused total)")

    print("\n  Interpretation:")
    pf  = stages["Prefill"]
    dec = stages["Decode KV-cache"]
    pf_pct  = 100 * pf["int_bytes"]  / pf["bytes_unf"]
    dec_pct = 100 * dec["int_bytes"] / dec["bytes_unf"]
    print(f"    Prefill fusion saves {pf_pct:.0f}% of prefill DRAM traffic (A = {pf['int_name']}).")
    print(f"    Decode  fusion saves {dec_pct:.0f}% of decode  DRAM traffic "
          f"(Scores = {dec['int_name']}).")
    Sc_pct = 100 * H * J_t / (H * J_t + H * J_t * D_head + H * D_head)
    print(f"    Scores is only {Sc_pct:.1f}% of per-step decode traffic (KV-cache dominates).")
    print("    MIPS and HDD have no intermediate → fusion gives no DRAM savings there.")

    return stages


# Workload sensitivity sweep

def run_workload_sweep(K=K, L=L, T=T, H=H, D_head=D_HEAD):
    """Vary P and D_head to show how fusion benefit changes with workload size.
    Prefill speedup = 1 + PxJ / (Dx(P+J)); grows as sequences lengthen."""
    B = BITS_PER_VALUE // 8

    print(f"\n{'═'*80}")
    print("  Workload Sensitivity — Fusion Energy Speedup (analytical)")
    print(f"  K={K}, L={L}, T={T}, H={H}")
    print(f"{'═'*80}")

    # sweep 1: vary P
    P_values  = [64, 128, 256, 512, 1024, 2048, 4096]
    GB_bits   = 1e9

    W = 10
    print(f"\n  Vary P (D_head={D_head} fixed).  J = P + {K}x{L} = P + {K*L}")
    print(f"  {'P':>{W}} {'J':>{W}} {'A size (Mb)':>{W+2}} {'Fits GB?':>{W}}"
          f" {'Pf speedup':>{W+2}} {'Dec speedup':>{W+2}}")
    print("  " + "─" * (W*5 + 14))

    for Pv in P_values:
        Jv   = Pv + K * L
        J_tv = Jv + T // 2
        A_b  = H * Pv * Jv * BITS_PER_VALUE
        fits = "yes" if A_b <= GB_bits else "NO (tile)"

        # prefill: unfused = 2H(PD + JD + PJ)B; fused = 2H(PD + JD)B
        pf_u = 2 * H * (Pv*D_head + Jv*D_head + Pv*Jv) * B
        pf_f = 2 * H * (Pv*D_head + Jv*D_head)          * B
        pf_x = pf_u / pf_f

        # decode per step: unfused = 2H(D + Jt*D + Jt)B; fused = 2H(D + Jt*D)B
        dec_u = 2 * H * (D_head + J_tv*D_head + J_tv) * B
        dec_f = 2 * H * (D_head + J_tv*D_head)         * B
        dec_x = dec_u / dec_f

        print(f"  {Pv:>{W}} {Jv:>{W}} {A_b/1e6:>{W+2}.1f} {fits:>{W}}"
              f" {pf_x:>{W+2}.2f}x {dec_x:>{W+2}.2f}x")

    # mark tiling threshold
    for Pv in P_values:
        Jv = Pv + K * L
        if H * Pv * Jv * BITS_PER_VALUE > GB_bits:
            print(f"  ↑ P>{Pv-1}: A exceeds GlobalBuffer → tiling required "
                  f"(FlashAttention algorithm)")
            break

    # sweep 2: vary D_head
    D_values  = [32, 64, 128, 256]
    Pv, Jv    = P, P + K * L

    print(f"\n  Vary D_head (P={Pv}, J={Jv} fixed)")
    print(f"  {'D_head':>{W}} {'AI unf (F/B)':>{W+2}} {'AI fus (F/B)':>{W+2}}"
          f" {'Pf speedup':>{W+2}} {'A% of unf bytes':>{W+4}}")
    print("  " + "─" * (W*4 + 18))

    for Dv in D_values:
        flops = 4 * H * Pv * Jv * Dv
        b_u   = 2 * H * (Pv*Dv + Jv*Dv + Pv*Jv) * B
        b_f   = 2 * H * (Pv*Dv + Jv*Dv)          * B
        ai_u  = flops / b_u
        ai_f  = flops / b_f
        spd   = b_u / b_f
        A_pct = 100 * 2 * H * Pv * Jv * B / b_u
        print(f"  {Dv:>{W}} {ai_u:>{W+2}.1f} {ai_f:>{W+2}.1f}"
              f" {spd:>{W+2}.2f}x {A_pct:>{W+4}.1f}%")

    print("\n  Key insight: larger D_head → A is a smaller fraction of total traffic")
    print("  → fusion saves less.  Longer sequences → A grows as PxJ → saves more.")


# Visualization

def plot_component_breakdown(
    results: dict,
    out_path: str = "RAG/experiment3/rag_flash_attention_components.png",
) -> None:
    # 3x3 grid: rows = DRAM/SRAM/MAC, cols = LPDDR4/5X/6; unfused vs fused per stage
    dram_names  = list(results["unfused"].keys())
    plot_stages = ["MIPS search", "HDD retrieval", "Prefill", "Decode KV-cache", "TOTAL"]
    short       = ["MIPS", "HDD", "Prefill", "Decode", "TOTAL"]
    unf_col     = "#4C72B0"
    fus_col     = "#DD8452"
    bar_w       = 0.35
    x           = np.arange(len(plot_stages))

    components = [("DRAM Energy (µJ)", 0), ("SRAM Energy (µJ)", 1), ("MAC Energy (µJ)", 2)]

    row_ymaxes = []
    for _, cidx in components:
        ymax = max(
            results[m][d].get(s, (0,)*4)[cidx] * 1e6
            for m in ("unfused", "fused")
            for d in dram_names
            for s in plot_stages
        )
        row_ymaxes.append(ymax)

    fig, axes = plt.subplots(3, 3, figsize=(16, 10),
                             gridspec_kw={"hspace": 0.6, "wspace": 0.1})

    for row, (comp_label, cidx) in enumerate(components):
        for col, dram_name in enumerate(dram_names):
            ax = axes[row, col]
            e_u = np.array([results["unfused"][dram_name].get(s, (0,)*4)[cidx] * 1e6
                            for s in plot_stages])
            e_f = np.array([results["fused"][dram_name].get(s, (0,)*4)[cidx]   * 1e6
                            for s in plot_stages])
            ax.bar(x - bar_w / 2, e_u, bar_w, label="Unfused", color=unf_col,
                   edgecolor="white", linewidth=0.5)
            ax.bar(x + bar_w / 2, e_f, bar_w, label="Fused",   color=fus_col,
                   edgecolor="white", linewidth=0.5)
            ax.set_xticks(x)
            ax.set_xticklabels(short, rotation=15, ha="right", fontsize=7)
            ax.set_ylim(0, row_ymaxes[row] * 1.3)

            if row == 0:
                ax.set_title(dram_name, fontsize=9)
            if col == 0:
                ax.set_ylabel(comp_label, fontsize=8)
            else:
                plt.setp(ax.get_yticklabels(), visible=False)

            if row == 0 and col == 0:
                ax.legend(framealpha=0.9, fontsize=7)

    fig.suptitle(
        "FlashAttention: DRAM / SRAM / MAC Energy — Unfused vs Fused, per DRAM Generation",
        fontsize=11)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\n[plot] saved → {out_path}")
    plt.close(fig)


def plot_fusion_comparison(
    results: dict,
    out_path: str = "RAG/experiment3/rag_flash_attention_fusion.png",
) -> None:
    # top: unfused vs fused bars per DRAM type; bottom: fusion speedup vs prompt length P
    dram_names  = list(results["unfused"].keys())
    plot_stages = ["MIPS search", "HDD retrieval", "Prefill", "Decode KV-cache", "TOTAL"]
    short       = ["MIPS", "HDD", "Prefill", "Decode", "TOTAL"]
    unf_col     = "#4C72B0"
    fus_col     = "#DD8452"
    bar_w       = 0.35
    x           = np.arange(len(plot_stages))

    fig = plt.figure(figsize=(14, 8))
    gs  = fig.add_gridspec(2, 3, height_ratios=[3, 2], hspace=0.5, wspace=0.08)

    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1], sharey=ax0)
    ax2 = fig.add_subplot(gs[0, 2], sharey=ax0)
    axes_top = [ax0, ax1, ax2]

    ax_sw = fig.add_subplot(gs[1, :])

    def _label_bars(ax, positions, values, y_max):
        for xpos, val in zip(positions, values):
            label = f"{val:.1f}" if val < 10 else f"{val:.0f}"
            y = max(val, y_max * 0.01)
            ax.text(xpos, y, label, ha="center", va="bottom",
                    fontsize=5, rotation=0)

    # top row: compute global y-max first so sharey works
    global_y_max = max(
        results["unfused"][d].get(s, (0.0,))[0] * 1e6
        for d in dram_names for s in plot_stages
    )
    axes_top[0].set_ylim(0, 100000)

    for col, (ax, dram_name) in enumerate(zip(axes_top, dram_names)):
        e_u = np.array([results["unfused"][dram_name].get(s, (0.0,))[0] * 1e6
                        for s in plot_stages])
        e_f = np.array([results["fused"][dram_name].get(s, (0.0,))[0] * 1e6
                        for s in plot_stages])
        ax.bar(x - bar_w / 2, e_u, bar_w, label="Unfused", color=unf_col,
               edgecolor="white", linewidth=0.5)
        ax.bar(x + bar_w / 2, e_f, bar_w, label="Fused",   color=fus_col,
               edgecolor="white", linewidth=0.5)

        _label_bars(ax, x - bar_w / 2, e_u, global_y_max)
        _label_bars(ax, x + bar_w / 2, e_f, global_y_max)

        ax.set_xticks(x)
        ax.set_xticklabels(short, rotation=15, ha="right")
        ax.set_title(dram_name)
        if col == 0:
            ax.set_ylabel("Energy (µJ)")
            ax.legend(framealpha=0.9)
        else:
            plt.setp(ax.get_yticklabels(), visible=False)

    # bottom: analytical speedup vs P
    P_vals       = [64, 128, 256, 512, 1024, 2048, 4096]
    B_bytes      = BITS_PER_VALUE // 8
    pf_speedups  = []
    dec_speedups = []
    for Pv in P_vals:
        Jv   = Pv + K * L
        J_tv = Jv + T // 2
        pf_u  = 2 * H * (Pv*D_HEAD + Jv*D_HEAD + Pv*Jv) * B_bytes
        pf_f  = 2 * H * (Pv*D_HEAD + Jv*D_HEAD)          * B_bytes
        dec_u = 2 * H * (D_HEAD + J_tv*D_HEAD + J_tv)    * B_bytes
        dec_f = 2 * H * (D_HEAD + J_tv*D_HEAD)            * B_bytes
        pf_speedups.append(pf_u / pf_f)
        dec_speedups.append(dec_u / dec_f)

    ax_sw.plot(P_vals, pf_speedups,  marker="o", label="Prefill",
               color=unf_col, linewidth=2)
    ax_sw.plot(P_vals, dec_speedups, marker="s", label="Decode",
               color=fus_col, linewidth=2)
    ax_sw.axvline(P, color="gray", linewidth=1.2, label=f"P={P} (default)")
    ax_sw.set_xscale("log", base=2)
    ax_sw.set_xlabel("Prompt length P")
    ax_sw.set_ylabel("DRAM Reduction (×)")
    ax_sw.set_title("Analytical Fusion Efficiency Gain vs. Prompt Length")
    ax_sw.legend(framealpha=0.9)

    fig.suptitle(
        "FlashAttention Fusion: Unfused vs Fused Energy per DRAM Generation",
        fontsize=11)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\n[plot] saved → {out_path}")
    plt.close(fig)


# Save results

def save_results_tables(
    results: dict,
    out_prefix: str = "RAG/rag_flash_attention",
) -> None:
    """Write per-component energy and latency CSV tables for unfused and fused."""
    import csv
    dram_names  = list(results["unfused"].keys())
    mappings    = ["unfused", "fused"]
    plot_stages = ["MIPS search", "HDD retrieval", "Prefill",
                   "Decode KV-cache", "TOTAL"]

    # one CSV per energy component
    for comp_label, cidx in [("dram_energy", 0), ("sram_energy", 1), ("mac_energy", 2)]:
        with open(f"{out_prefix}_{comp_label}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Mapping", "Stage"] + [f"{d}_uJ" for d in dram_names])
            for m in mappings:
                for s in plot_stages:
                    w.writerow([m, s]
                               + [f"{results[m][d].get(s, (0,)*4)[cidx]*1e6:.4f}"
                                  for d in dram_names])
        print(f"[table] saved → {out_prefix}_{comp_label}.csv")

    # Latency (ms)
    with open(f"{out_prefix}_latency.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Mapping", "Stage"] + [f"{d}_ms" for d in dram_names])
        for m in mappings:
            for s in plot_stages:
                w.writerow([m, s]
                           + [f"{results[m][d].get(s, (0,)*4)[3]*1e3:.4f}"
                              for d in dram_names])
    print(f"[table] saved → {out_prefix}_latency.csv")


if __name__ == "__main__":
    flash_results = run_flash_benchmark(
        D_embed = D_EMB,
        N_docs  = N_DOCS,
        K       = K,
        L       = L,
        P       = P,
        T       = T,
    )
    run_roofline_analysis()
    run_fusion_cascade()
    run_workload_sweep()
    plot_fusion_comparison(flash_results)
    plot_component_breakdown(flash_results)
    save_results_tables(flash_results)
