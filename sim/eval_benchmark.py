import sys
import torch
import numpy as np
from sim.train_kaggle_bundle import (
    EntityCompoundActorCritic,
    compute_masks,
    select_sparring_opponent_action,
    load_warmstart_compatible,
    DIR_DX,
    DIR_DY,
    MOVE_DIST_SCALE,
)
from sim.bludrut_env import BludrutBrawlEnv, ActionSpec


def evaluate_model(
    model_path: str,
    n_matches: int = 50,
    base_seed: int = 5000,
    fixed_spawn: bool = False,
    colosseum_doors: bool = False,
    full_map: bool = False,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EntityCompoundActorCritic(128).to(device)
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    load_warmstart_compatible(model, sd)
    model.eval()

    n_kiters = 5 if (colosseum_doors or full_map) else 4
    total_envs = n_kiters * n_matches
    eval_envs = []
    k_ids = []
    agent_sides = []
    max_t = 150.0 if full_map else 90.0
    max_steps = int(max_t / 0.10)

    for k_id in range(n_kiters):
        for m in range(n_matches):
            e = BludrutBrawlEnv(
                seed=base_seed + k_id * 100 + m,
                target_kills=1,
                max_match_time=max_t,
                arena_colosseum=(not full_map),
                colosseum_doors=(colosseum_doors and not full_map),
            )
            e.reset()
            if fixed_spawn and not full_map:
                e.p0.x, e.p0.y = 400.0, 360.0
                e.p1.x, e.p1.y = 700.0, 360.0
            eval_envs.append(e)
            k_ids.append(k_id)
            agent_sides.append(0 if m < (n_matches // 2) else 1)

    alive_mask = [True] * total_envs
    ep_steps = [0] * total_envs
    strafe_dirs = [1.0] * total_envs
    cell_counts: dict = {}
    door_crossings = [0] * total_envs
    h = torch.zeros(1, total_envs, 128, device=device)

    with torch.no_grad():
        for _ in range(max_steps):
            active_idx = [idx for idx, act in enumerate(alive_mask) if act]
            if not active_idx:
                break
            obs_batch = np.array(
                [
                    eval_envs[i]._get_obs(eval_envs[i].p0, eval_envs[i].p1)
                    if agent_sides[i] == 0
                    else eval_envs[i]._get_obs(eval_envs[i].p1, eval_envs[i].p0)
                    for i in active_idx
                ],
                dtype=np.float32,
            )
            masks = [
                compute_masks(eval_envs[i].p0, eval_envs[i].p1)
                if agent_sides[i] == 0
                else compute_masks(eval_envs[i].p1, eval_envs[i].p0)
                for i in active_idx
            ]
            cm_batch = np.array([m[0] for m in masks], dtype=bool)
            mm_batch = np.array([m[1] for m in masks], dtype=bool)

            idx_t = torch.tensor(active_idx, dtype=torch.long, device=device)
            to = torch.tensor(obs_batch, dtype=torch.float32, device=device).unsqueeze(1)
            cm_t = torch.tensor(cm_batch, dtype=torch.bool, device=device).unsqueeze(1)
            mm_t = torch.tensor(mm_batch, dtype=torch.bool, device=device).unsqueeze(1)
            ca, ma, da, ra, _, _, h_sub = model.act_deterministic(to, h[:, idx_t, :], cm_t, mm_t)
            h[:, idx_t, :] = h_sub

            ca_np = ca.squeeze(1).cpu().numpy()
            ma_np = ma.squeeze(1).cpu().numpy()
            da_np = da.squeeze(1).cpu().numpy()
            ra_np = ra.squeeze(1).cpu().numpy()

            for pos, env_i in enumerate(active_idx):
                e = eval_envs[env_i]
                k_id = k_ids[env_i]
                side = agent_sides[env_i]
                m_act = int(ma_np[pos])
                d_idx = int(da_np[pos])
                r_scale = MOVE_DIST_SCALE[int(ra_np[pos])]
                agent_act = ActionSpec(
                    int(ca_np[pos]),
                    m_act,
                    DIR_DX[d_idx] * r_scale if m_act > 0 else 0.0,
                    DIR_DY[d_idx] * r_scale if m_act > 0 else 0.0,
                )
                me_ent = e.p0 if side == 0 else e.p1
                opp_ent = e.p1 if side == 0 else e.p0
                if k_id == 2:
                    if opp_ent.y >= 420.0:
                        strafe_dirs[env_i] = -1.0
                    elif opp_ent.y <= (325.0 if (colosseum_doors or full_map) else 280.0):
                        strafe_dirs[env_i] = 1.0
                opp_act = select_sparring_opponent_action(
                    k_id, opp_ent, me_ent, strafe_dir=strafe_dirs[env_i], colosseum_doors=(colosseum_doors or full_map)
                )
                prev_cell = me_ent.cell
                if side == 0:
                    _, _, done, _ = e.step(agent_act, opp_act)
                else:
                    _, _, done, _ = e.step(opp_act, agent_act)
                cell_counts[me_ent.cell] = cell_counts.get(me_ent.cell, 0) + 1
                if me_ent.cell != prev_cell:
                    door_crossings[env_i] += 1
                ep_steps[env_i] += 1
                if done:
                    alive_mask[env_i] = False

    res = {}
    for k_id in range(n_kiters):
        sl = range(k_id * n_matches, (k_id + 1) * n_matches)
        w = sum(
            1 for i in sl
            if (eval_envs[i].p0_kills > eval_envs[i].p1_kills if agent_sides[i] == 0 else eval_envs[i].p1_kills > eval_envs[i].p0_kills)
        )
        l = sum(
            1 for i in sl
            if (eval_envs[i].p1_kills > eval_envs[i].p0_kills if agent_sides[i] == 0 else eval_envs[i].p0_kills > eval_envs[i].p1_kills)
        )
        d = n_matches - w - l
        avg_len = sum(ep_steps[i] for i in sl) / float(n_matches)
        avg_doors = sum(door_crossings[i] for i in sl) / float(n_matches)
        res[f"k{k_id+1}"] = {
            "win": w, "loss": l, "draw": d, "wr": w / float(n_matches),
            "avg_len": avg_len, "avg_doors": avg_doors,
        }
    total_ticks = max(1, sum(cell_counts.values()))
    res["_meta"] = {
        "n_kiters": n_kiters,
        "cell_pct": {c: cnt / total_ticks * 100.0 for c, cnt in sorted(cell_counts.items(), key=lambda kv: -kv[1])},
        "avg_doors": sum(door_crossings) / float(total_envs),
    }
    return res


def print_table(results_dict, seed_title):
    print("\n" + "=" * 95)
    print(f"BENCHMARK RESULTS: {seed_title}")
    print("=" * 95)
    models = list(results_dict.keys())
    n_kiters = results_dict[models[0]]["_meta"]["n_kiters"]
    k_keys = [f"k{i+1}" for i in range(n_kiters)]
    header = f"{'Kiter':<6} | " + " | ".join([f"{m:<26}" for m in models])
    print(header)
    print("-" * len(header))

    for k in k_keys:
        row = f"{k:<6} | "
        for m in models:
            r = results_dict[m][k]
            res_str = f"{r['win']}W/{r['loss']}L/{r['draw']}D ({r['wr']*100:.1f}%)"
            row += f"{res_str:<26} | "
        print(row[:-3])

    print("-" * len(header))
    total_row = f"{'TOTAL':<6} | "
    for m in models:
        tw = sum(results_dict[m][k]["win"] for k in k_keys)
        tl = sum(results_dict[m][k]["loss"] for k in k_keys)
        td = sum(results_dict[m][k]["draw"] for k in k_keys)
        total_m = tw + tl + td
        res_str = f"{tw}W/{tl}L/{td}D ({tw/total_m*100:.1f}%)"
        total_row += f"{res_str:<26} | "
    print(total_row[:-3])
    print("=" * 95)
    for m in models:
        meta = results_dict[m]["_meta"]
        cells_str = " | ".join([f"{c}: {pct:.1f}%" for c, pct in list(meta["cell_pct"].items())[:5]])
        print(f"  [{m}] Doors/match: {meta['avg_doors']:.2f} | Cells: {cells_str}")


if __name__ == "__main__":
    raw_args = sys.argv[1:]
    doors = "--doors" in raw_args
    full_map = "--full-map" in raw_args
    pos_args = [a for a in raw_args if a not in ("--doors", "--full-map")]

    base_seed = int(pos_args[0]) if len(pos_args) > 0 else 5000
    n = int(pos_args[1]) if len(pos_args) > 1 else 50
    extra_paths = pos_args[2:]

    if extra_paths:
        models = {p.split("/")[-1]: p for p in extra_paths}
    else:
        models = {
            "Stage3 Best": "sim/weights/stage3_fullmap_v1/bludrut_ppo_warrior_best.pt",
            "Stage3 Final": "sim/weights/stage3_fullmap_v1/weights/bludrut_ppo_warrior_ckpt.pt",
        }

    print(f"Evaluating {len(models)} models on {n} matches/kiter (base_seed={base_seed}, doors={doors}, full_map={full_map})...")
    res = {}
    for name, path in models.items():
        print(f" -> Running {name} ({path})...")
        res[name] = evaluate_model(
            path, n_matches=n, base_seed=base_seed, fixed_spawn=False, colosseum_doors=doors, full_map=full_map
        )

    mode_str = "Stage 3 Full Map Dual-Side" if full_map else ("Stage 2 Doors ON Dual-Side" if doors else "Stage 1 Doors OFF Dual-Side")
    print_table(res, f"{mode_str} | Seeds {base_seed}..{base_seed+n-1}")
