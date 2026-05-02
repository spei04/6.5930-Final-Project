"""
flash_rag.py — DRAM energy comparison of four RAG pipeline architectures (Jin et al., 2024).

Pipelines: Sequential, Conditional, branching, and loopIng

Energy model: unfused DRAM traffic (tile_shape=1, upper bound on DRAM traffic):
  MIPS:    3 x D x N x 32 bits x energy_per_bit
  HDD:     HardDisk (seek + read) + DRAM staging write
  Prefill: 6 x H x P x J x D x 32 bits x energy_per_bit
  Decode:  6 x H x D_HEAD x J_t x T x 32 bits x energy_per_bit
             where J_t = J + T//2

Pipeline totals:
  Sequential  : 1xMIPS + 1xHDD + Prefill(P,J) + Decode(J,T)
  Conditional : Router + p_retrievex(MIPS+HDD) + E[Prefill] + E[Decode]
  Branching   : Router + BxMIPS(N/B) + BxHDD + Prefill(P, P+BxKxL) + Decode
  Loop        : Rx[MIPS + HDD + Prefill(J_i) + Decode(J_i,T_partial)]
                  J_i = P + ixKxL + (i-1)xT_partial
"""

import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

_project_root      = Path(__file__).resolve().parent.parent
_hwcomponents_root = _project_root / "hwcomponents"
for p in [str(_hwcomponents_root), str(_project_root)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from RAG.models.storage import HardDisk

# Workload parameters
H       = 32     # attention heads
D_HEAD  = 64     # per-head dimension
D_EMB   = 384    # sentence-transformer embedding dim (all-MiniLM-L6-v2)
N_DOCS  = 8      # corpus size
K       = 3      # top-K chunks retrieved per search
L       = 120    # avg tokens per chunk
P       = 256    # base prompt tokens
T       = 100    # decode steps

BITS_PER_VALUE = 32   # float32
DIE_BITS       = 16 * 10**9

# DRAM configs
DRAM_CONFIGS = {
    # MAC energy: Horowitz (2014) FP32 MAC = 4.6 pJ at 45nm (3.7 pJ multiply +
    #   0.9 pJ add). Scaled per Stillmaker & Baas (2017) ~0.7x per generation:
    #   28nm→4.6 pJ, 16nm→3.2 pJ, 7nm→2.2 pJ. 10nm interpolated log-linearly
    #   between 16nm and 7nm: 3.2 x (2.2/3.2)^0.57 ≈ 2.6 pJ.
    # SRAM energy: CACTI 7 (Balasubramonian et al. 2017) midpoint of reported ranges:
    #   16nm: 40–60 fJ/bit → 0.050 pJ/bit
    #   10nm: 25–40 fJ/bit → 0.033 pJ/bit
    #    7nm: 15–25 fJ/bit → 0.020 pJ/bit
    "LPDDR4":  {"energy_pj_bit": 8.00,  "bandwidth_bps": 3.2e9,
                "sram_energy_pj_bit": 0.050,  # CACTI 7, 16 nm
                "mac_energy_pj_op":   3.20,   # Horowitz 2014 + Stillmaker & Baas, 16 nm
                "leak_power_w": 2.750e-13 * DIE_BITS,
                "area_m2":      4.271e-15 * DIE_BITS},
    "LPDDR5X": {"energy_pj_bit": 5.00,  "bandwidth_bps": 9.6e9,
                "sram_energy_pj_bit": 0.033,  # CACTI 7, 10 nm
                "mac_energy_pj_op":   2.60,   # Horowitz 2014 + Stillmaker & Baas, 10 nm
                "leak_power_w": 5.250e-14 * DIE_BITS,
                "area_m2":      2.293e-15 * DIE_BITS},
    "LPDDR6":  {"energy_pj_bit": 3.95,  "bandwidth_bps": 14.4e9,
                "sram_energy_pj_bit": 0.020,  # CACTI 7, 7 nm
                "mac_energy_pj_op":   2.20,   # Horowitz 2014 + Stillmaker & Baas, 7 nm
                "leak_power_w": 4.188e-14 * DIE_BITS,
                "area_m2":      1.875e-15 * DIE_BITS},
}

# Pipeline hyperparameters
P_RETRIEVE   = 0.6   # Conditional: probability retrieval is triggered
B_BRANCHES   = 3     # Branching:   number of domain-specific retrieval branches
R_ROUNDS     = 3     # Loop:        number of iterative retrieve-generate rounds


# Analytical stage energy / latency

def _mips(D: int, N: int, epb: float, bw: float) -> tuple:
    """Unfused DRAM traffic for dot-product search: 3 x D x N elements x 32 bits."""
    bits = 3 * D * N * BITS_PER_VALUE
    return bits * epb, bits / bw


def _hdd(K: int, L: int, epb: float, bw: float) -> tuple:
    """HDD read of KxL tokens plus DRAM staging write."""
    hdd        = HardDisk()
    chunk_bits = K * L * H * D_HEAD * BITS_PER_VALUE
    hdd_r      = hdd.read(bits_per_action=chunk_bits)
    dram_w_e   = chunk_bits * epb
    dram_w_l   = chunk_bits / bw
    return (hdd_r.energy + dram_w_e,
            hdd.seek_latency + hdd_r.latency + dram_w_l)


def _prefill(H: int, P: int, J: int, D: int, epb: float, bw: float) -> tuple:
    """Unfused DRAM traffic for QK^T + AV attention: 6 x HxPxJxD elements x 32 bits."""
    elements = 6 * H * P * J * D
    bits     = elements * BITS_PER_VALUE
    return bits * epb, bits / bw


def _decode(H: int, D_HEAD: int, J: int, T: int, epb: float, bw: float) -> tuple:
    """Unfused DRAM traffic for T decode steps: 6 x HxD_HEADxJ_txT elements x 32 bits,
    where J_t = J + T//2 (mid-step context approximation)."""
    J_t      = J + T // 2
    elements = 6 * H * D_HEAD * J_t * T
    bits     = elements * BITS_PER_VALUE
    return bits * epb, bits / bw


# Pipeline definitions
# Each returns a dict:  category → (total_energy_J, total_latency_s)

def _sequential(D_embed, N_docs, K, L, P, T, epb, bw):
    """Query → MIPS → HDD → Prefill(P, J) → Decode(J, T). One retrieval pass per query."""
    J = P + K * L
    E_m, L_m = _mips(D_embed, N_docs, epb, bw)
    E_h, L_h = _hdd(K, L, epb, bw)
    E_p, L_p = _prefill(H, P, J, D_HEAD, epb, bw)
    E_d, L_d = _decode(H, D_HEAD, J, T, epb, bw)
    return {
        "MIPS search":    (E_m, L_m),
        "HDD retrieval":  (E_h, L_h),
        "Prefill":        (E_p, L_p),
        "Decode":         (E_d, L_d),
    }


def _conditional(D_embed, N_docs, K, L, P, T, epb, bw,
                 p_retrieve: float = P_RETRIEVE):
    """Confidence-gated pipeline. Retrieval fires with probability p_retrieve;
    expected energy and latency are weighted across both paths."""
    J_with    = P + K * L   # context when retrieval fires
    J_without = P           # context when retrieval is skipped

    # router reads query embedding from DRAM
    E_router = D_embed * BITS_PER_VALUE * epb
    L_router = D_embed * BITS_PER_VALUE / bw

    E_m, L_m = _mips(D_embed, N_docs, epb, bw)
    E_h, L_h = _hdd(K, L, epb, bw)
    E_ret_exp = p_retrieve * (E_m + E_h)
    L_ret_exp = p_retrieve * (L_m + L_h)

    # path-weighted average over retrieval vs. no-retrieval
    E_p_w, L_p_w = _prefill(H, P, J_with,    D_HEAD, epb, bw)
    E_p_o, L_p_o = _prefill(H, P, J_without, D_HEAD, epb, bw)
    E_p_exp = p_retrieve * E_p_w + (1 - p_retrieve) * E_p_o
    L_p_exp = p_retrieve * L_p_w + (1 - p_retrieve) * L_p_o

    E_d_w, L_d_w = _decode(H, D_HEAD, J_with,    T, epb, bw)
    E_d_o, L_d_o = _decode(H, D_HEAD, J_without, T, epb, bw)
    E_d_exp = p_retrieve * E_d_w + (1 - p_retrieve) * E_d_o
    L_d_exp = p_retrieve * L_d_w + (1 - p_retrieve) * L_d_o

    return {
        "MIPS search":    (E_router + E_ret_exp, L_router + L_ret_exp),
        "HDD retrieval":  (0.0, 0.0),   # folded into MIPS row above
        "Prefill":        (E_p_exp, L_p_exp),
        "Decode":         (E_d_exp, L_d_exp),
    }


def _branching(D_embed, N_docs, K, L, P, T, epb, bw,
               B: int = B_BRANCHES):
    """Router dispatches query to B domain-specific indices (each with N/B docs).
    All branches are searched; chunks are concatenated into one context for prefill."""
    N_per_branch = max(1, N_docs // B)
    J_branch     = P + B * K * L   # combined context from all branches

    E_router = D_embed * BITS_PER_VALUE * epb
    L_router = D_embed * BITS_PER_VALUE / bw

    # B MIPS searches on smaller per-branch indices; total traffic ≈ sequential
    E_m1, L_m1 = _mips(D_embed, N_per_branch, epb, bw)
    E_mips_total = B * E_m1
    L_mips_seq   = B * L_m1          # conservative: branches run sequentially
    L_mips_par   = L_m1              # optimistic: branches run in parallel

    E_h1, L_h1 = _hdd(K, L, epb, bw)
    E_hdd_total = B * E_h1
    L_hdd_seq   = B * L_h1
    L_hdd_par   = L_h1

    E_p, L_p = _prefill(H, P, J_branch, D_HEAD, epb, bw)
    E_d, L_d = _decode(H, D_HEAD, J_branch, T, epb, bw)

    return {
        "MIPS search":    (E_router + E_mips_total, L_router + L_mips_seq),
        "HDD retrieval":  (E_hdd_total, L_hdd_seq),
        "Prefill":        (E_p, L_p),
        "Decode":         (E_d, L_d),
        "_parallel_latency": L_router + L_mips_par + L_hdd_par + L_p + L_d,
    }


def _loop(D_embed, N_docs, K, L, P, T, epb, bw,
          R: int = R_ROUNDS):
    """R iterative retrieve-generate rounds with growing context.
    J_i = P + ixKxL + (i-1)xT_partial; full generation only on the last round."""
    T_partial = max(1, T // R)

    E_mips_total = 0.0; L_mips_total = 0.0
    E_hdd_total  = 0.0; L_hdd_total  = 0.0
    E_pf_total   = 0.0; L_pf_total   = 0.0
    E_dec_total  = 0.0; L_dec_total  = 0.0

    E_m, L_m = _mips(D_embed, N_docs, epb, bw)
    E_h, L_h = _hdd(K, L, epb, bw)

    for i in range(1, R + 1):
        # context grows with each round's new chunks and partial answers
        J_i = P + i * K * L + (i - 1) * T_partial
        T_i = T if i == R else T_partial   # full decode only on last round

        E_p_i, L_p_i = _prefill(H, P, J_i, D_HEAD, epb, bw)
        E_d_i, L_d_i = _decode(H, D_HEAD, J_i, T_i, epb, bw)

        E_mips_total += E_m;   L_mips_total += L_m
        E_hdd_total  += E_h;   L_hdd_total  += L_h
        E_pf_total   += E_p_i; L_pf_total   += L_p_i
        E_dec_total  += E_d_i; L_dec_total  += L_d_i

    return {
        "MIPS search":   (E_mips_total, L_mips_total),
        "HDD retrieval": (E_hdd_total,  L_hdd_total),
        "Prefill":       (E_pf_total,   L_pf_total),
        "Decode":        (E_dec_total,  L_dec_total),
    }


# Main benchmark

def run_pipeline_comparison(
    D_embed: int = D_EMB,
    N_docs:  int = N_DOCS,
    K:       int = K,
    L:       int = L,
    P:       int = P,
    T:       int = T,
    p_retrieve: float = P_RETRIEVE,
    B:       int = B_BRANCHES,
    R:       int = R_ROUNDS,
):
    """Run all four RAG pipeline architectures across LPDDR4/5X/6.
    Prints per-pipeline stage breakdown and cross-pipeline summary table."""
    J_base   = P + K * L
    T_partial = max(1, T // R)

    print(f"\n  [Pipeline params]  D_embed={D_embed}  N_docs={N_docs}  "
          f"K={K}  L≈{L}  P={P}  J_base={J_base}  T={T}")
    print(f"  Conditional: p_retrieve={p_retrieve:.0%}  "
          f"Branching: B={B} branches (N/branch={N_docs//B})  "
          f"Loop: R={R} rounds  T_partial={T_partial}")

    DISPLAY_STAGES = ["MIPS search", "HDD retrieval", "Prefill", "Decode"]
    dram_names     = list(DRAM_CONFIGS.keys())

    # results[pipeline][dram] = {stage: (energy_J, latency_s), "TOTAL": ...}
    results = {}

    pipelines = {
        f"Sequential":                  lambda epb, bw: _sequential(
            D_embed, N_docs, K, L, P, T, epb, bw),
        f"Conditional (p={p_retrieve:.0%})": lambda epb, bw: _conditional(
            D_embed, N_docs, K, L, P, T, epb, bw, p_retrieve),
        f"Branching (B={B})":           lambda epb, bw: _branching(
            D_embed, N_docs, K, L, P, T, epb, bw, B),
        f"Loop (R={R})":                lambda epb, bw: _loop(
            D_embed, N_docs, K, L, P, T, epb, bw, R),
    }

    for pipe_name, pipe_fn in pipelines.items():
        results[pipe_name] = {}
        for dram_name, cfg in DRAM_CONFIGS.items():
            epb = cfg["energy_pj_bit"] * 1e-12
            bw  = cfg["bandwidth_bps"]
            r   = pipe_fn(epb, bw)
            # strip internal keys (prefixed with _) before summing
            stage_items = {s: v for s, v in r.items() if not s.startswith("_")}
            total_e = sum(e for e, _ in stage_items.values())
            total_l = sum(l for _, l in stage_items.values())
            stage_items["TOTAL"] = (total_e, total_l)
            results[pipe_name][dram_name] = stage_items

    # per-pipeline stage breakdown
    W = 16
    for pipe_name in pipelines:
        print(f"\n{'═'*75}")
        print(f"  {pipe_name}")
        print(f"{'═'*75}")

        # Energy
        print(f"\n  {'Stage':<20}" + "".join(f"{d:>{W}}" for d in dram_names))
        print("  " + "-" * (20 + W * len(dram_names)))
        for s in DISPLAY_STAGES + ["TOTAL"]:
            row = f"  {s:<20}"
            for d in dram_names:
                e = results[pipe_name][d].get(s, (0.0, 0.0))[0] * 1e6
                row += f"{e:>{W}.3f}"
            print(row)
        print(f"  {'(µJ)':<20}")

        # Latency
        print(f"\n  {'Stage':<20}" + "".join(f"{d:>{W}}" for d in dram_names))
        print("  " + "-" * (20 + W * len(dram_names)))
        for s in DISPLAY_STAGES + ["TOTAL"]:
            row = f"  {s:<20}"
            for d in dram_names:
                l = results[pipe_name][d].get(s, (0.0, 0.0))[1] * 1e3
                row += f"{l:>{W}.3f}"
            print(row)
        print(f"  {'(ms)':<20}")

    # cross-pipeline summary tables
    pipe_names = list(pipelines.keys())
    W2 = 26

    for dram_name in dram_names:
        print(f"\n{'═'*75}")
        print(f"  Cross-pipeline summary — {dram_name}  "
              f"({DRAM_CONFIGS[dram_name]['energy_pj_bit']} pJ/bit)")
        print(f"{'═'*75}")

        seq_e = results["Sequential"][dram_name]["TOTAL"][0]
        seq_l = results["Sequential"][dram_name]["TOTAL"][1]

        # Energy
        print(f"\n  {'Pipeline':<{W2}}{'Energy (µJ)':>12}{'vs Sequential':>15}")
        print("  " + "-" * (W2 + 27))
        for pipe_name in pipe_names:
            e = results[pipe_name][dram_name]["TOTAL"][0]
            print(f"  {pipe_name:<{W2}}{e*1e6:>12.3f}{e/seq_e:>14.3f}x")

        # Latency
        print(f"\n  {'Pipeline':<{W2}}{'Latency (ms)':>12}{'vs Sequential':>15}")
        print("  " + "-" * (W2 + 27))
        for pipe_name in pipe_names:
            l = results[pipe_name][dram_name]["TOTAL"][1]
            print(f"  {pipe_name:<{W2}}{l*1e3:>12.3f}{l/seq_l:>14.3f}x")

    # cross-DRAM summary
    W3 = 16
    print(f"\n{'═'*75}")
    print("  Cross-DRAM summary — Total energy (µJ) per pipeline")
    print(f"{'═'*75}")
    print(f"\n  {'Pipeline':<{W2}}" + "".join(f"{d:>{W3}}" for d in dram_names))
    print("  " + "-" * (W2 + W3 * len(dram_names)))
    for pipe_name in pipe_names:
        row = f"  {pipe_name:<{W2}}"
        for d in dram_names:
            row += f"{results[pipe_name][d]['TOTAL'][0]*1e6:>{W3}.3f}"
        print(row)

    print(f"\n  {'Pipeline':<{W2}}" + "".join(f"{d:>{W3}}" for d in dram_names))
    print("  " + "-" * (W2 + W3 * len(dram_names)))
    for pipe_name in pipe_names:
        row = f"  {pipe_name:<{W2}}"
        for d in dram_names:
            e_d = results[pipe_name][d]["TOTAL"][0]
            e_4 = results[pipe_name]["LPDDR4"]["TOTAL"][0]
            row += f"{e_d/e_4:>{W3}.3f}x"
        print(row)
    print(f"  {'(ratio vs LPDDR4)':<{W2}}")

    # loop RAG context sizes
    print(f"\n  Loop RAG context sizes per round (J_i):")
    print(f"  {'Round i':<12}{'J_i (tokens)':>16}{'J_t mid (tokens)':>18}"
          f"{'Prefill energy LPDDR4 (µJ)':>28}")
    epb4 = DRAM_CONFIGS["LPDDR4"]["energy_pj_bit"] * 1e-12
    bw4  = DRAM_CONFIGS["LPDDR4"]["bandwidth_bps"]
    for i in range(1, R + 1):
        J_i    = P + i * K * L + (i - 1) * T_partial
        J_t_i  = J_i + T_partial // 2
        e_pf_i = _prefill(H, P, J_i, D_HEAD, epb4, bw4)[0] * 1e6
        print(f"  {i:<12}{J_i:>16}{J_t_i:>18}{e_pf_i:>28.3f}")

    return results, pipe_names, dram_names


# Component energy parameters
# SRAM and MAC energy per bit/op are co-scaled with the process node for each DRAM generation.


def _stage_mac_ops_all(pipe_name, D_embed=D_EMB, N_docs=N_DOCS):
    """Return dict of stage → MAC op count for the given pipeline name."""
    J_base    = P + K * L
    T_partial = max(1, T // R_ROUNDS)

    if "Sequential" in pipe_name:
        J_t = J_base + T // 2
        return {
            "MIPS search":   D_embed * N_docs,
            "HDD retrieval": 0,
            "Prefill":       2 * H * P * J_base * D_HEAD,
            "Decode":        2 * H * D_HEAD * J_t * T,
        }
    elif "Conditional" in pipe_name:
        J_with = J_base; J_without = P
        J_t_w  = J_with + T // 2; J_t_o = J_without + T // 2
        return {
            "MIPS search":   D_embed + P_RETRIEVE * D_embed * N_docs,
            "HDD retrieval": 0,
            "Prefill":       2 * H * P * D_HEAD * (P_RETRIEVE * J_with
                                                    + (1 - P_RETRIEVE) * J_without),
            "Decode":        2 * H * D_HEAD * (P_RETRIEVE * J_t_w * T
                                               + (1 - P_RETRIEVE) * J_t_o * T),
        }
    elif "Branching" in pipe_name:
        N_per    = max(1, N_docs // B_BRANCHES)
        J_branch = P + B_BRANCHES * K * L
        J_t      = J_branch + T // 2
        return {
            "MIPS search":   D_embed + B_BRANCHES * D_embed * N_per,
            "HDD retrieval": 0,
            "Prefill":       2 * H * P * J_branch * D_HEAD,
            "Decode":        2 * H * D_HEAD * J_t * T,
        }
    elif "Loop" in pipe_name:
        mac_pf = 0; mac_dec = 0
        for i in range(1, R_ROUNDS + 1):
            J_i   = P + i * K * L + (i - 1) * T_partial
            T_i   = T if i == R_ROUNDS else T_partial
            J_t_i = J_i + T_i // 2
            mac_pf  += 2 * H * P * J_i * D_HEAD
            mac_dec += 2 * H * D_HEAD * J_t_i * T_i
        return {
            "MIPS search":   R_ROUNDS * D_embed * N_docs,
            "HDD retrieval": 0,
            "Prefill":       mac_pf,
            "Decode":        mac_dec,
        }
    return {"MIPS search": 0, "HDD retrieval": 0, "Prefill": 0, "Decode": 0}


def _compute_flash_rag_components(results, pipe_names, dram_names):
    """Returns components[pipe][dram][stage] = (dram_µJ, sram_µJ, mac_µJ).

    SRAM traffic mirrors DRAM traffic for compute stages (unfused, tile_shape=1).
    HDD has no SRAM or MAC cost."""
    components = {}
    for pipe_name in pipe_names:
        components[pipe_name] = {}
        mac_ops = _stage_mac_ops_all(pipe_name)
        for dram_name in dram_names:
            epb_pJ      = DRAM_CONFIGS[dram_name]["energy_pj_bit"]
            sram_pj_bit = DRAM_CONFIGS[dram_name]["sram_energy_pj_bit"]
            mac_pj_op   = DRAM_CONFIGS[dram_name]["mac_energy_pj_op"]
            # SRAM energy scales proportionally to DRAM energy at this process node
            
            sram_ratio  = sram_pj_bit / epb_pJ
            stage_comp  = {}
            for stage in ["MIPS search", "HDD retrieval", "Prefill", "Decode"]:
                dram_J = results[pipe_name][dram_name].get(stage, (0.0, 0.0))[0]
                if stage == "HDD retrieval":
                    stage_comp[stage] = (dram_J * 1e6, 0.0, 0.0)
                else:
                    sram_J = dram_J * sram_ratio
                    mac_J  = mac_ops.get(stage, 0) * mac_pj_op * 1e-12
                    stage_comp[stage] = (dram_J * 1e6, sram_J * 1e6, mac_J * 1e6)
            d_tot = sum(v[0] for v in stage_comp.values())
            s_tot = sum(v[1] for v in stage_comp.values())
            m_tot = sum(v[2] for v in stage_comp.values())
            stage_comp["TOTAL"] = (d_tot, s_tot, m_tot)
            components[pipe_name][dram_name] = stage_comp
    return components


# Visualization

def plot_pipeline_comparison(
    results: dict,
    pipe_names: list,
    dram_names: list,
    out_path: str = "RAG/experiment2/flash_rag_pipelines.png",
) -> None:
    """1x3 stacked bar subplots (one per DRAM) + stage fraction table."""
    stages  = ["MIPS search", "HDD retrieval", "Prefill", "Decode"]
    colors  = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    n_pipes = len(pipe_names)
    x       = np.arange(n_pipes)
    short_labels = [
        p.split(" ")[0] if "Sequential" in p else
        "Cond." if "Conditional" in p else
        p.split(" ")[0]
        for p in pipe_names
    ]

    fig, axes = plt.subplots(1, len(dram_names), figsize=(14, 5), sharey=True)
    for col, (ax, dram_name) in enumerate(zip(axes, dram_names)):
        bottoms = np.zeros(n_pipes)
        for color, stage in zip(colors, stages):
            vals = np.array([
                results[p][dram_name].get(stage, (0.0, 0.0))[0] * 1e6
                for p in pipe_names
            ])
            ax.bar(x, vals, bottom=bottoms, label=stage, color=color,
                   edgecolor="white", linewidth=0.5)
            bottoms += vals
        ax.set_title(dram_name)
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, rotation=15, ha="right")
        ax.set_ylabel("Energy (µJ)" if col == 0 else "")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Stage", loc="upper right",
               bbox_to_anchor=(1.0, 1.0), framealpha=0.9)
    fig.suptitle("RAG Pipeline Topology Energy Comparison by DRAM Technology")
    fig.tight_layout(rect=[0, 0, 0.88, 1])
    fig.savefig(out_path, dpi=150)
    print(f"\n[plot] saved → {out_path}")
    plt.close(fig)

    # stage fraction table
    print("\n=== Stage Fraction of Total Energy (LPDDR4) ===")
    W = 14
    print(f'  {"Stage":<16}' + "".join(f"{p:>{W}}" for p in pipe_names))
    print("  " + "-" * (16 + W * len(pipe_names)))
    for stage in stages:
        row = f"  {stage:<16}"
        for p in pipe_names:
            total = results[p]["LPDDR4"]["TOTAL"][0]
            stage_e = results[p]["LPDDR4"].get(stage, (0.0, 0.0))[0]
            frac = stage_e / total if total > 0 else 0.0
            row += f"{frac:>{W}.1%}"
        print(row)


def plot_component_breakdown_flash_rag(
    components: dict,
    pipe_names: list,
    dram_names: list,
    out_path: str = "RAG/experiment2/flash_rag_components.png",
) -> None:
    """1x3 subplots (one per DRAM): stacked DRAM/SRAM/MAC bars, pipelines on x-axis."""
    plot_stages = ["MIPS search", "HDD retrieval", "Prefill", "Decode"]
    dram_col  = "#4C72B0"
    sram_col  = "#DD8452"
    mac_col   = "#55A868"
    x         = np.arange(len(pipe_names))
    bar_w     = 0.5
    short_labels = [
        "Seq." if "Sequential" in p else
        "Cond." if "Conditional" in p else
        "Branch." if "Branching" in p else
        "Loop"
        for p in pipe_names
    ]

    fig, axes = plt.subplots(1, len(dram_names), figsize=(14, 5), sharey=True)
    e_max = max(
        sum(components[p][d].get(s, (0,0,0))[0]
            + components[p][d].get(s, (0,0,0))[1]
            + components[p][d].get(s, (0,0,0))[2]
            for s in plot_stages)
        for p in pipe_names for d in dram_names
    )
    axes[0].set_ylim(0, e_max * 1.3)

    for col, (ax, dram_name) in enumerate(zip(axes, dram_names)):
        dv = np.array([sum(components[p][dram_name].get(s,(0,0,0))[0] for s in plot_stages)
                       for p in pipe_names])
        sv = np.array([sum(components[p][dram_name].get(s,(0,0,0))[1] for s in plot_stages)
                       for p in pipe_names])
        mv = np.array([sum(components[p][dram_name].get(s,(0,0,0))[2] for s in plot_stages)
                       for p in pipe_names])
        ax.bar(x, dv,    bar_w, color=dram_col, label="DRAM", edgecolor="white", linewidth=0.5)
        ax.bar(x, sv,    bar_w, bottom=dv,    color=sram_col, label="SRAM", edgecolor="white", linewidth=0.5)
        ax.bar(x, mv,    bar_w, bottom=dv+sv, color=mac_col,  label="MAC",  edgecolor="white", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, rotation=15, ha="right")
        ax.set_title(dram_name)
        if col == 0:
            ax.set_ylabel("Energy (µJ)")
            ax.legend(framealpha=0.9)
        else:
            plt.setp(ax.get_yticklabels(), visible=False)

    fig.suptitle("RAG Pipeline Energy: DRAM / SRAM / MAC Breakdown by DRAM Technology")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\n[plot] saved → {out_path}")
    plt.close(fig)


def plot_latency_flash_rag(
    results: dict,
    pipe_names: list,
    dram_names: list,
    out_path: str = "RAG/experiment2/flash_rag_latency.png",
) -> None:
    """Grouped bar chart: pipelines on x-axis, one bar per DRAM type."""
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    n_pipes = len(pipe_names)
    n_drams = len(dram_names)
    bar_w   = 0.22
    x       = np.arange(n_pipes)
    short_labels = [
        "Seq." if "Sequential" in p else
        "Cond." if "Conditional" in p else
        "Branch." if "Branching" in p else
        "Loop"
        for p in pipe_names
    ]

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (dram_name, color) in enumerate(zip(dram_names, colors)):
        latencies = [results[p][dram_name]["TOTAL"][1] * 1e3 for p in pipe_names]
        offsets   = x + (i - n_drams / 2 + 0.5) * bar_w
        ax.bar(offsets, latencies, bar_w, label=dram_name, color=color,
               edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, rotation=15, ha="right")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("RAG Pipeline Total Latency by DRAM Technology")
    ax.legend(title="DRAM", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"\n[plot] saved → {out_path}")
    plt.close(fig)


# Save results as CSV tables

def save_results_tables(
    results: dict,
    pipe_names: list,
    dram_names: list,
    components: dict = None,
    out_prefix: str = "RAG/flash_rag",
) -> None:
    """Write energy, latency, and per-component CSV tables."""
    import csv
    display_stages = ["MIPS search", "HDD retrieval", "Prefill", "Decode", "TOTAL"]

    # Energy (DRAM µJ)
    with open(f"{out_prefix}_energy.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Pipeline", "Stage"] + [f"{d}_energy_uJ" for d in dram_names])
        for pipe_name in pipe_names:
            for s in display_stages:
                w.writerow([pipe_name, s]
                           + [f"{results[pipe_name][d].get(s, (0,0))[0]*1e6:.4f}"
                              for d in dram_names])
    print(f"[table] saved → {out_prefix}_energy.csv")

    # Latency (ms)
    with open(f"{out_prefix}_latency.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Pipeline", "Stage"] + [f"{d}_latency_ms" for d in dram_names])
        for pipe_name in pipe_names:
            for s in display_stages:
                w.writerow([pipe_name, s]
                           + [f"{results[pipe_name][d].get(s, (0,0))[1]*1e3:.4f}"
                              for d in dram_names])
    print(f"[table] saved → {out_prefix}_latency.csv")

    # Per-component energy (DRAM / SRAM / MAC µJ)
    if components is not None:
        with open(f"{out_prefix}_components.csv", "w", newline="") as f:
            w = csv.writer(f)
            header = ["Pipeline", "Stage"]
            for d in dram_names:
                header += [f"{d}_DRAM_uJ", f"{d}_SRAM_uJ", f"{d}_MAC_uJ"]
            w.writerow(header)
            for pipe_name in pipe_names:
                for s in display_stages:
                    row = [pipe_name, s]
                    for d in dram_names:
                        dv, sv, mv = components[pipe_name][d].get(s, (0.0, 0.0, 0.0))
                        row += [f"{dv:.4f}", f"{sv:.4f}", f"{mv:.4f}"]
                    w.writerow(row)
        print(f"[table] saved → {out_prefix}_components.csv")


# Main

if __name__ == "__main__":
    results, pipe_names, dram_names = run_pipeline_comparison(
        D_embed    = D_EMB,
        N_docs     = N_DOCS,
        K          = K,
        L          = L,
        P          = P,
        T          = T,
        p_retrieve = P_RETRIEVE,
        B          = B_BRANCHES,
        R          = R_ROUNDS,
    )
    plot_pipeline_comparison(results, pipe_names, dram_names)
    components = _compute_flash_rag_components(results, pipe_names, dram_names)
    plot_component_breakdown_flash_rag(components, pipe_names, dram_names)
    plot_latency_flash_rag(results, pipe_names, dram_names)
    save_results_tables(results, pipe_names, dram_names, components)
