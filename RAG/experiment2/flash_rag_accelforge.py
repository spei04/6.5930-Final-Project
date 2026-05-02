"""
flash_rag_accelforge.py — Four RAG pipeline topologies evaluated with AccelForge

Same four pipelines as flash_rag.py (Sequential, Conditional, Branching, Loop)
but energy and latency are computed via AccelForge Spec evaluations rather than
analytical formulas. Uses the same DRAM_CONFIGS and workload parameters as
rag_accelforge.py (Experiment 1), including H_KV=4 (GQA).

Unfused mapping: temporal loops inside GlobalBuffer (tile_shape=1) — upper bound
on DRAM traffic, matching Experiments 1 and 3.
"""

import sys
import textwrap
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

_project_root      = Path(__file__).resolve().parent.parent.parent
_accelforge_root   = _project_root / "accelforge"
_hwcomponents_root = _project_root / "hwcomponents"
for p in [str(_hwcomponents_root), str(_project_root), str(_accelforge_root)]:
    if p not in sys.path:
        sys.path.insert(0, p)

import accelforge as af
from RAG.models.storage import HardDisk

# ── Workload parameters ────────────────────────────────────────────────────────
H       = 32     # Q heads
H_KV    = 4      # K,V heads (GQA)
D_HEAD  = 64
D_EMB   = 384
N_DOCS  = 8
K       = 3
L       = 120
P       = 256
T       = 100

BITS_PER_VALUE = 32
DIE_BITS       = 16 * 10**9

# ── DRAM configs ───────────────────────────────────────────────────────────────
# MAC energy: Horowitz (2014) FP32 MAC = 4.6 pJ at 45nm (3.7 pJ multiply +
#   0.9 pJ add). Scaled per Stillmaker & Baas (2017) ~0.7× per generation:
#   28nm=4.6 pJ → 16nm=3.2 pJ → 7nm=2.2 pJ. 10nm interpolated log-linearly
#   between 16nm and 7nm: 3.2 × (2.2/3.2)^0.57 ≈ 2.6 pJ.
# SRAM energy: CACTI 7 (Balasubramonian et al. 2017) midpoint ranges:
#   16nm: 40–60 fJ/bit → 0.050 pJ/bit
#   10nm: 25–40 fJ/bit → 0.033 pJ/bit
#   7nm:  15–25 fJ/bit → 0.020 pJ/bit
DRAM_CONFIGS = {
    "LPDDR4":  {"energy_pj_bit": 8.00,  "bandwidth_bps": 3.2e9,
                "sram_energy_pj_bit": 0.050,  # CACTI 7, 16 nm
                "mac_energy_pj_op":   3.20,   # Horowitz 2014 + Stillmaker & Baas, 16 nm
                "leak_power_w": 2.750e-13 * DIE_BITS, "area_m2": 4.271e-15 * DIE_BITS},
    "LPDDR5X": {"energy_pj_bit": 5.00,  "bandwidth_bps": 9.6e9,
                "sram_energy_pj_bit": 0.033,  # CACTI 7, 10 nm
                "mac_energy_pj_op":   2.60,   # Horowitz 2014 + Stillmaker & Baas, 10 nm
                "leak_power_w": 5.250e-14 * DIE_BITS, "area_m2": 2.293e-15 * DIE_BITS},
    "LPDDR6":  {"energy_pj_bit": 3.95,  "bandwidth_bps": 14.4e9,
                "sram_energy_pj_bit": 0.020,  # CACTI 7, 7 nm
                "mac_energy_pj_op":   2.20,   # Horowitz 2014 + Stillmaker & Baas, 7 nm
                "leak_power_w": 4.188e-14 * DIE_BITS, "area_m2": 1.875e-15 * DIE_BITS},
}

ACCEL_CONFIG = {"sram_bw_bps": 1e12, "mac_throughput_ops": 1e12}

P_RETRIEVE = 0.6
B_BRANCHES = 3
R_ROUNDS   = 3


# ── AccelForge YAML builders ───────────────────────────────────────────────────

def _arch_yaml(cfg):
    e_dram  = cfg["energy_pj_bit"]      * 1e-12
    lt_dram = 1.0 / cfg["bandwidth_bps"]
    e_sram  = cfg["sram_energy_pj_bit"] * 1e-12
    lt_sram = 1.0 / ACCEL_CONFIG["sram_bw_bps"]
    e_mac   = cfg["mac_energy_pj_op"]   * 1e-12
    lt_mac  = 1.0 / ACCEL_CONFIG["mac_throughput_ops"]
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


def _mips_wl(D, N):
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


def _prefill_qk_wl(Hv, P, J, D):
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


def _prefill_av_wl(Hv, P, J, D):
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


def _decode_qk_wl(Hv, J_t, D):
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


def _decode_av_wl(Hv, J_t, D):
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


def _unfused_map(tensor_names, einsum_name, rank_vars):
    tensors_str = ", ".join(tensor_names)
    return (
        "mapping:\n  nodes:\n"
        f"  - !Storage\n    tensors: [{tensors_str}]\n    component: MainMemory\n"
        f"  - !Storage\n    tensors: [{tensors_str}]\n    component: GlobalBuffer\n"
        + "\n".join(f"  - !Temporal\n    rank_variable: {r}\n    tile_shape: 1"
                    for r in rank_vars)
        + f"\n  - !Compute\n    einsum: {einsum_name}\n    component: MAC\n"
    )


def _run(arch, wl, mp):
    """Evaluate one AccelForge spec; return (dram_energy_J, latency_s)."""
    import tempfile, os
    with tempfile.NamedTemporaryFile(mode="w", suffix="_arch.yaml",     delete=False) as fa, \
         tempfile.NamedTemporaryFile(mode="w", suffix="_workload.yaml", delete=False) as fw, \
         tempfile.NamedTemporaryFile(mode="w", suffix="_mapping.yaml",  delete=False) as fm:
        fa.write(arch); arch_p = fa.name
        fw.write(wl);   wl_p   = fw.name
        fm.write(mp);   mp_p   = fm.name
    try:
        spec   = af.Spec.from_yaml(arch_p, wl_p, mp_p)
        result = spec.evaluate_mapping()
        raw    = result.energy(per_component=True, per_tensor=True, per_action=True)
        dram_e = sum(v for k, v in raw.items() if k[0] == "MainMemory")
        return dram_e, result.latency()
    finally:
        os.unlink(arch_p); os.unlink(wl_p); os.unlink(mp_p)


# ── Stage helpers ──────────────────────────────────────────────────────────────

def _mips(D, N, arch):
    # AccelForge drops size-1 dimensions; clamp N to ≥ 2 to keep 'n' in scope.
    N_eff = max(N, 2)
    e, l = _run(arch, _mips_wl(D, N_eff),
                _unfused_map(["Query", "Index", "Score"], "MIPS", ["d", "n"]))
    # Scale back linearly if we inflated N
    return e * N / N_eff, l * N / N_eff


def _hdd(K, L, cfg):
    hdd        = HardDisk()
    chunk_bits = K * L * H * D_HEAD * BITS_PER_VALUE
    hdd_r      = hdd.read(bits_per_action=chunk_bits)
    return (hdd_r.energy + chunk_bits * cfg["energy_pj_bit"] * 1e-12,
            hdd.seek_latency + hdd_r.latency + chunk_bits / cfg["bandwidth_bps"])


def _prefill(Hv, P, J, D, arch):
    r4d = ["h", "p", "j", "d"]
    qk_e, qk_l = _run(arch, _prefill_qk_wl(Hv, P, J, D),
                       _unfused_map(["Q", "K", "A"], "QK", r4d))
    av_e, av_l = _run(arch, _prefill_av_wl(Hv, P, J, D),
                       _unfused_map(["A", "V", "O"], "AV", r4d))
    return qk_e + av_e, qk_l + av_l


def _decode(Hv, D_head, J, T, arch):
    J_t = J + T // 2
    r3d = ["h", "jt", "d"]
    dqk_e, dqk_l = _run(arch, _decode_qk_wl(Hv, J_t, D_head),
                         _unfused_map(["Q_new", "K_cache", "Scores"], "DecodeQK", r3d))
    dav_e, dav_l = _run(arch, _decode_av_wl(Hv, J_t, D_head),
                         _unfused_map(["Scores", "V_cache", "O"], "DecodeAV", r3d))
    return (dqk_e + dav_e) * T, (dqk_l + dav_l) * T


# ── Pipeline topologies ────────────────────────────────────────────────────────

def _sequential(D_embed, N_docs, K, L, P, T, arch, cfg):
    J = P + K * L
    return {"MIPS search":   _mips(D_embed, N_docs, arch),
            "HDD retrieval": _hdd(K, L, cfg),
            "Prefill":       _prefill(H, P, J, D_HEAD, arch),
            "Decode":        _decode(H, D_HEAD, J, T, arch)}


def _conditional(D_embed, N_docs, K, L, P, T, arch, cfg, p=P_RETRIEVE):
    J_w, J_o = P + K * L, P
    E_r, L_r = _mips(D_embed, 1, arch)
    E_m, L_m = _mips(D_embed, N_docs, arch)
    E_h, L_h = _hdd(K, L, cfg)
    E_pw, L_pw = _prefill(H, P, J_w, D_HEAD, arch)
    E_po, L_po = _prefill(H, P, J_o, D_HEAD, arch)
    E_dw, L_dw = _decode(H, D_HEAD, J_w, T, arch)
    E_do, L_do = _decode(H, D_HEAD, J_o, T, arch)
    return {
        "MIPS search":   (E_r + p*(E_m+E_h),    L_r + p*(L_m+L_h)),
        "HDD retrieval": (0.0, 0.0),
        "Prefill":       (p*E_pw + (1-p)*E_po,  p*L_pw + (1-p)*L_po),
        "Decode":        (p*E_dw + (1-p)*E_do,  p*L_dw + (1-p)*L_do),
    }


def _branching(D_embed, N_docs, K, L, P, T, arch, cfg, B=B_BRANCHES):
    N_per = max(1, N_docs // B)
    J_b   = P + B * K * L
    E_r, L_r   = _mips(D_embed, 1, arch)
    E_m1, L_m1 = _mips(D_embed, N_per, arch)
    E_h1, L_h1 = _hdd(K, L, cfg)
    E_p, L_p   = _prefill(H, P, J_b, D_HEAD, arch)
    E_d, L_d   = _decode(H, D_HEAD, J_b, T, arch)
    return {
        "MIPS search":   (E_r + B*E_m1, L_r + B*L_m1),
        "HDD retrieval": (B*E_h1,       B*L_h1),
        "Prefill":       (E_p, L_p),
        "Decode":        (E_d, L_d),
    }


def _loop(D_embed, N_docs, K, L, P, T, arch, cfg, R=R_ROUNDS):
    T_p = max(1, T // R)
    E_m, L_m = _mips(D_embed, N_docs, arch)
    E_h, L_h = _hdd(K, L, cfg)
    totals = {"MIPS search": [0,0], "HDD retrieval": [0,0],
              "Prefill": [0,0], "Decode": [0,0]}
    for i in range(1, R + 1):
        J_i = P + i*K*L + (i-1)*T_p
        T_i = T if i == R else T_p
        E_p, L_p = _prefill(H, P, J_i, D_HEAD, arch)
        E_d, L_d = _decode(H, D_HEAD, J_i, T_i, arch)
        totals["MIPS search"][0]   += E_m; totals["MIPS search"][1]   += L_m
        totals["HDD retrieval"][0] += E_h; totals["HDD retrieval"][1] += L_h
        totals["Prefill"][0]       += E_p; totals["Prefill"][1]       += L_p
        totals["Decode"][0]        += E_d; totals["Decode"][1]        += L_d
    return {s: tuple(v) for s, v in totals.items()}


# ── Benchmark ──────────────────────────────────────────────────────────────────

def run_pipeline_comparison(D_embed=D_EMB, N_docs=N_DOCS, K=K, L=L,
                             P=P, T=T, p_retrieve=P_RETRIEVE,
                             B=B_BRANCHES, R=R_ROUNDS):
    J_base = P + K * L
    print(f"\n  [AccelForge pipeline params]  D_embed={D_embed}  N_docs={N_docs}  "
          f"K={K}  L={L}  P={P}  J_base={J_base}  T={T}")

    pipelines = {
        "Sequential":                     lambda a, c: _sequential(D_embed, N_docs, K, L, P, T, a, c),
        f"Conditional (p={p_retrieve:.0%})": lambda a, c: _conditional(D_embed, N_docs, K, L, P, T, a, c, p_retrieve),
        f"Branching (B={B})":             lambda a, c: _branching(D_embed, N_docs, K, L, P, T, a, c, B),
        f"Loop (R={R})":                  lambda a, c: _loop(D_embed, N_docs, K, L, P, T, a, c, R),
    }

    dram_names = list(DRAM_CONFIGS.keys())
    results    = {}

    for pipe_name, pipe_fn in pipelines.items():
        results[pipe_name] = {}
        for dram_name, cfg in DRAM_CONFIGS.items():
            print(f"  {pipe_name} / {dram_name} ...", flush=True)
            arch  = _arch_yaml(cfg)
            r     = pipe_fn(arch, cfg)
            total_e = sum(e for e, _ in r.values())
            total_l = sum(l for _, l in r.values())
            r["TOTAL"] = (total_e, total_l)
            results[pipe_name][dram_name] = r

    pipe_names = list(pipelines.keys())
    _print_tables(results, pipe_names, dram_names)
    return results, pipe_names, dram_names


def _print_tables(results, pipe_names, dram_names):
    W = 16
    stages = ["MIPS search", "HDD retrieval", "Prefill", "Decode", "TOTAL"]
    for pipe_name in pipe_names:
        print(f"\n{'═'*70}\n  {pipe_name}\n{'═'*70}")
        print(f"\n  {'Stage':<20}" + "".join(f"{d:>{W}}" for d in dram_names))
        print("  " + "-"*(20 + W*len(dram_names)))
        for s in stages:
            row = f"  {s:<20}"
            for d in dram_names:
                row += f"{results[pipe_name][d].get(s,(0,0))[0]*1e6:>{W}.3f}"
            print(row)
        print(f"  {'(µJ)':<20}")


# ── Visualization ──────────────────────────────────────────────────────────────

def plot_pipeline_comparison(results, pipe_names, dram_names,
                             out_path=None):
    if out_path is None:
        out_path = str(Path(__file__).parent / "flash_rag_accelforge_pipelines.png")
    stages = ["MIPS search", "HDD retrieval", "Prefill", "Decode"]
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    x      = np.arange(len(pipe_names))
    short  = ["Seq.", "Cond.", "Branch.", "Loop"]

    fig, axes = plt.subplots(1, len(dram_names), figsize=(14, 5), sharey=True)
    for col, (ax, dram_name) in enumerate(zip(axes, dram_names)):
        bottoms = np.zeros(len(pipe_names))
        for color, stage in zip(colors, stages):
            vals = np.array([results[p][dram_name].get(stage,(0,0))[0]*1e6
                             for p in pipe_names])
            ax.bar(x, vals, bottom=bottoms, label=stage, color=color,
                   edgecolor="white", linewidth=0.5)
            bottoms += vals
        ax.set_title(dram_name)
        ax.set_xticks(x)
        ax.set_xticklabels(short, rotation=15, ha="right")
        if col == 0:
            ax.set_ylabel("Energy (µJ)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Stage", loc="upper right",
               bbox_to_anchor=(1.0, 1.0), framealpha=0.9)
    fig.suptitle("RAG Pipeline Topology Energy — AccelForge (Unfused)")
    fig.tight_layout(rect=[0, 0, 0.88, 1])
    fig.savefig(out_path, dpi=150)
    print(f"\n[plot] saved → {out_path}")
    plt.close(fig)


def plot_latency(results, pipe_names, dram_names, out_path=None):
    if out_path is None:
        out_path = str(Path(__file__).parent / "flash_rag_accelforge_latency.png")
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    x      = np.arange(len(pipe_names))
    bar_w  = 0.22
    short  = ["Seq.", "Cond.", "Branch.", "Loop"]

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (dram_name, color) in enumerate(zip(dram_names, colors)):
        lats    = [results[p][dram_name]["TOTAL"][1]*1e3 for p in pipe_names]
        offsets = x + (i - len(dram_names)/2 + 0.5) * bar_w
        ax.bar(offsets, lats, bar_w, label=dram_name, color=color,
               edgecolor="white", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(short, rotation=15, ha="right")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("RAG Pipeline Latency — AccelForge (Unfused)")
    ax.legend(title="DRAM", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"\n[plot] saved → {out_path}")
    plt.close(fig)


def save_tables(results, pipe_names, dram_names,
                out_prefix=None):
    import csv
    if out_prefix is None:
        out_prefix = str(Path(__file__).parent / "flash_rag_accelforge")
    stages = ["MIPS search", "HDD retrieval", "Prefill", "Decode", "TOTAL"]

    with open(f"{out_prefix}_energy.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Pipeline", "Stage"] + [f"{d}_uJ" for d in dram_names])
        for p in pipe_names:
            for s in stages:
                w.writerow([p, s] + [f"{results[p][d].get(s,(0,0))[0]*1e6:.4f}"
                                     for d in dram_names])
    print(f"[table] saved → {out_prefix}_energy.csv")

    with open(f"{out_prefix}_latency.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Pipeline", "Stage"] + [f"{d}_ms" for d in dram_names])
        for p in pipe_names:
            for s in stages:
                w.writerow([p, s] + [f"{results[p][d].get(s,(0,0))[1]*1e3:.4f}"
                                     for d in dram_names])
    print(f"[table] saved → {out_prefix}_latency.csv")


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    results, pipe_names, dram_names = run_pipeline_comparison()
    plot_pipeline_comparison(results, pipe_names, dram_names)
    plot_latency(results, pipe_names, dram_names)
    save_tables(results, pipe_names, dram_names)
