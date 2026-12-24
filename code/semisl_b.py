"""semisl_b.py - Phase 3 SemiSL B wave (registry v1.3 14.7 tree '04_Semi_Supervised_Learning' [B]), first-pass S.

    python p3/semisl_b.py --model dash
Same setting as semisl.py (fixed 10 % labelled split, seed 777 for the split): classification on Crop36 (36 classes,
reference = the same ClsNet trained in the same job on the labelled 10 % only), segmentation on KITTI-STEP 96 x 320
(19 classes, reference = SegNet on the labelled 10 % only). Classical graph / margin methods run on CPU on the frozen
ResNet-18 Crop36 features (data/crop36_r18.npz, PCA 50), reference = logistic regression on the labelled 10 %.
Pass: training loss decreased (trained methods) and the metric above the supervised-only reference.
Compact Workshop implementations of each method's core; deviations in NOTES / result.json.
"""
import argparse
import copy
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import DATA, common, finish, loss_decreased, make_run, seed  # noqa: E402
from semisl import (ClsNet, SegNet, acc_of, colour_strong, cutmix_box, seg_eval, strong_img,  # noqa: E402
                    supervised_cls, supervised_seg, to_x, weak_img)
from sslkit import ema  # noqa: E402

NOTES = {
    "temporal_ensembling": "Temporal Ensembling (Laine & Aila 2017): per-sample EMA of past predictions (alpha 0.6, "
                           "bias-corrected) as target for the unlabelled crops, MSE on probabilities, Gaussian ramp-up "
                           "to weight 10",
    "ict": "ICT (Verma et al. 2019): EMA teacher (0.999); student on mixup of two unlabelled batches (Beta(1,1)) "
           "matches the mixup of teacher probabilities (MSE, ramp-up to weight 10)",
    "fast_swa": "fast-SWA (Athiwaratkun et al. 2019): Pi-model consistency (two weak views, MSE, ramp-up to 10); in "
                "the last 30 % a cyclic learning rate and weight averaging every 50 steps; BN statistics recomputed "
                "for the averaged model; evaluated = averaged model",
    "dash": "Dash (Xu et al. 2021): FixMatch whose unlabelled samples are selected by a dynamic loss threshold "
            "rho_t = C gamma^-(t-1) rho_hat (C 1.0001, gamma 1.27, t = stage of 1/10 of the steps, rho_hat = mean "
            "labelled loss after warm-up)",
    "adamatch": "AdaMatch (Berthelot et al. 2022) for SSL: relative confidence threshold (0.9 x mean labelled weak "
                "confidence), distribution alignment of unlabelled to labelled class marginals, ramped weight",
    "s4l": "S4L-Rotation (Zhai et al. 2019): supervised loss on the labelled crops + 4-way rotation prediction on all "
           "crops (shared trunk, separate head, weight 1)",
    "cutmix_seg": "CutMix-Seg (French et al. 2020): mean teacher (0.99); the student on CutMix of two unlabelled frames "
                  "matches the CutMix of teacher predictions (CE on confident pixels, p > 0.95)",
    "classmix": "ClassMix (Olsson et al. 2021): mean teacher (0.99); mask = pixels of a random half of the classes the "
                "teacher predicts in frame A, A pasted over B, CE to the mixed teacher labels weighted by the "
                "fraction of confident pixels (p > 0.968)",
    "label_spreading": "Label Spreading (Zhou et al. 2004): sklearn LabelSpreading, kNN graph (k 7), alpha 0.2",
    "laprls": "LapRLS (Belkin et al. 2006): kernel least squares (RBF) with a graph-Laplacian manifold term (kNN 10), "
              "one-vs-rest, closed form on a 4000-crop subset",
    "tsvm": "TSVM (Joachims 1999) simplified: linear SVM on the labelled crops, unlabelled crops labelled by it, then "
            "C* raised in 5 steps with pseudo-label re-assignment each step (one-vs-rest)",
}
CLS = ("temporal_ensembling", "ict", "fast_swa", "dash", "adamatch", "s4l")
SEG = ("cutmix_seg", "classmix")
CPU = ("label_spreading", "laprls", "tsvm")


def ramp(step, total, w=10.0, frac=0.4):
    t = min(1.0, step / max(1, frac * total))
    return w * math.exp(-5 * (1 - t) ** 2)


def run_classical(m, run):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    z = np.load(DATA / "crop36_r18.npz")
    ftr, ytr, fte, yte = z["f_train"], z["y_train"], z["f_test"], z["y_test"]
    sc = StandardScaler().fit(ftr)
    pca = PCA(50, random_state=777).fit(sc.transform(ftr))
    xtr, xte = pca.transform(sc.transform(ftr)), pca.transform(sc.transform(fte))
    split = np.random.default_rng(777)
    lab = split.choice(len(xtr), len(xtr) // 10, replace=False)
    ref = float((LogisticRegression(max_iter=2000).fit(xtr[lab], ytr[lab]).predict(xte) == yte).mean())
    if m == "label_spreading":
        from sklearn.semi_supervised import LabelSpreading
        y = np.full(len(xtr), -1)
        y[lab] = ytr[lab]
        mdl = LabelSpreading(kernel="knn", n_neighbors=7, alpha=0.2, max_iter=100).fit(xtr, y)
        val = float((mdl.predict(xte) == yte).mean())
    elif m == "laprls":
        from sklearn.metrics.pairwise import rbf_kernel
        from sklearn.neighbors import kneighbors_graph
        rng = np.random.default_rng(777)
        unl = np.setdiff1d(np.arange(len(xtr)), lab)
        sub = np.concatenate([lab, rng.choice(unl, min(len(unl), max(0, 4000 - len(lab))), replace=False)])
        X = xtr[sub]
        nl = len(lab)
        g = 1.0 / (X.shape[1] * X.var())
        K = rbf_kernel(X, X, gamma=g)
        W = kneighbors_graph(X, 10, mode="connectivity", include_self=False)
        W = 0.5 * (W + W.T).toarray()
        L = np.diag(W.sum(1)) - W
        J = np.zeros((len(X), len(X)))
        J[:nl, :nl] = np.eye(nl)
        Y = np.zeros((len(X), 36))
        Y[np.arange(nl), ytr[lab]] = 1
        gA, gI = 1e-3, 1e-2
        alpha = np.linalg.solve(J @ K + gA * nl * np.eye(len(X)) + gI * nl / len(X) ** 2 * (L @ K), Y)
        val = float((np.argmax(rbf_kernel(xte, X, gamma=g) @ alpha, 1) == yte).mean())
    else:                                                                    # tsvm
        from sklearn.svm import LinearSVC
        unl = np.setdiff1d(np.arange(len(xtr)), lab)
        svm = LinearSVC(C=1.0, max_iter=5000).fit(xtr[lab], ytr[lab])
        pl = svm.predict(xtr[unl])
        for k, cs in enumerate((0.01, 0.03, 0.1, 0.3, 1.0)):
            w = np.concatenate([np.ones(len(lab)), np.full(len(unl), cs)])
            svm = LinearSVC(C=1.0, max_iter=5000).fit(np.concatenate([xtr[lab], xtr[unl]]),
                                                      np.concatenate([ytr[lab], pl]), sample_weight=w)
            pl = svm.predict(xtr[unl])
            run.log(k, acc=float((svm.predict(xte) == yte).mean()))
        val = float((svm.predict(xte) == yte).mean())
    ok = val > ref
    return finish(run, "pass" if ok else "fail", "above the supervised-only reference" if ok else
                  "not above the supervised-only reference", "test top-1 (36 classes, R18 features)", val, ref,
                  NOTES[m] + f"; {len(lab)} labelled / {len(xtr) - len(lab)} unlabelled crops")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--mu", type=int, default=4)
    ap.add_argument("--max-min", type=float, default=120)
    a = ap.parse_args()
    m = a.model
    run = make_run(f"semib_{m}", "SEMISL_B", "S-fit" if m in CPU else "S-train", a.max_min)
    if m in CPU:
        return run_classical(m, run)
    s = seed()
    rng = np.random.default_rng(s)
    torch.manual_seed(s)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = np.random.default_rng(777)
    notes = NOTES[m]
    step = 0
    if m in CLS:
        data, _ = common.load_crops(dev)
        xtr, ytr = data["train"]
        xte, yte = data["test"]
        lab = split.choice(len(xtr), len(xtr) // 10, replace=False)
        xl, yl = xtr[lab], ytr[lab]
        xu = xtr[np.setdiff1d(np.arange(len(xtr)), lab)]
        ref_net = supervised_cls(xl, yl, 36, a.steps, a.bs, dev, np.random.default_rng(s + 1))
        ref = acc_of(ref_net, xte, yte)
        del ref_net
        net = ClsNet(36).to(dev)
        rot_head = nn.Linear(128, 4).to(dev)
        params = list(net.parameters()) + (list(rot_head.parameters()) if m == "s4l" else [])
        opt = torch.optim.SGD(params, 0.03, momentum=0.9, nesterov=True, weight_decay=5e-4)
        teacher = copy.deepcopy(net) if m == "ict" else None
        Z = torch.zeros(len(xu), 36, device=dev)
        visits = torch.zeros(len(xu), device=dev)
        swa, n_swa = None, 0
        rho_hat, warm = None, a.steps // 10
        for step in range(a.steps):
            i = torch.from_numpy(rng.choice(len(xl), a.bs)).to(dev)
            x_l, y_l = xl[i], yl[i]
            j = torch.from_numpy(rng.choice(len(xu), a.bs * a.mu)).to(dev)
            x_u = xu[j]
            lo_l = net(weak_img(x_l))[0]
            loss = F.cross_entropy(lo_l, y_l)
            w = ramp(step, a.steps)
            if m == "temporal_ensembling":
                p = F.softmax(net(weak_img(x_u))[0], 1)
                with torch.no_grad():
                    visits[j] += 1
                    Z[j] = 0.6 * Z[j] + 0.4 * p.detach()
                    tgt = Z[j] / (1 - 0.6 ** visits[j]).unsqueeze(1)
                loss = loss + w * F.mse_loss(p, tgt)
            elif m == "ict":
                with torch.no_grad():
                    pt = F.softmax(teacher(weak_img(x_u))[0], 1)
                perm = torch.randperm(len(x_u), device=dev)
                lam = float(np.random.default_rng(step).beta(1.0, 1.0))
                xm = lam * weak_img(x_u) + (1 - lam) * weak_img(x_u)[perm]
                loss = loss + w * F.mse_loss(F.softmax(net(xm)[0], 1), lam * pt + (1 - lam) * pt[perm])
            elif m == "fast_swa":
                p1, p2 = F.softmax(net(weak_img(x_u))[0], 1), F.softmax(net(weak_img(x_u))[0], 1)
                loss = loss + w * F.mse_loss(p1, p2.detach())
            elif m in ("dash", "adamatch"):
                with torch.no_grad():
                    pw = F.softmax(net(weak_img(x_u))[0], 1)
                    if m == "adamatch":
                        pl_ = F.softmax(lo_l.detach(), 1)
                        pw = pw * (pl_.mean(0) / pw.mean(0).clamp_min(1e-6))
                        pw = pw / pw.sum(1, keepdim=True)
                        mask = (pw.max(1).values >= 0.9 * pl_.max(1).values.mean()).float()
                    else:
                        if step == warm:
                            rho_hat = loss.item()
                        if rho_hat is None:
                            mask = torch.zeros(len(x_u), device=dev)
                        else:
                            t = 1 + (step - warm) // max(1, a.steps // 10)
                            rho = 1.0001 * 1.27 ** (-(t - 1)) * rho_hat
                            mask = (-(pw.max(1).values.clamp_min(1e-8).log()) < rho).float()
                ls = F.cross_entropy(net(strong_img(x_u))[0], pw.argmax(1), reduction="none")
                loss = loss + (min(1.0, step / (0.4 * a.steps)) if m == "adamatch" else 1.0) * (ls * mask).mean()
            elif m == "s4l":
                xa = torch.cat([x_l, x_u[: a.bs]])
                r = torch.randint(0, 4, (len(xa),), device=dev)
                xr = torch.stack([torch.rot90(xx, int(k), dims=(1, 2)) for xx, k in zip(xa, r)])
                loss = loss + F.cross_entropy(rot_head(net.f(weak_img(xr))), r)
            if m == "fast_swa" and step >= 0.7 * a.steps:
                cyc = ((step - int(0.7 * a.steps)) % 50) / 50
                for g in opt.param_groups:
                    g["lr"] = 0.03 * (1 - cyc) + 0.003 * cyc
            opt.zero_grad()
            loss.backward()
            opt.step()
            if teacher is not None:
                ema(teacher, net, 0.999)
            if m == "fast_swa" and step >= 0.7 * a.steps and (step - int(0.7 * a.steps)) % 50 == 49:
                if swa is None:
                    swa = copy.deepcopy(net)
                else:
                    for ps, pn in zip(swa.parameters(), net.parameters()):
                        ps.data.mul_(n_swa / (n_swa + 1)).add_(pn.data / (n_swa + 1))
                n_swa += 1
            if step % 25 == 0:
                run.log(step, loss=loss.item())
            if run.out_of_time():
                break
        if swa is not None:                                         # recompute BN statistics for the average
            for mod in swa.modules():
                if isinstance(mod, nn.BatchNorm2d):
                    mod.reset_running_stats()
                    mod.momentum = None
            swa.train()
            with torch.no_grad():
                for k in range(0, len(xtr), 512):
                    swa(weak_img(xtr[k:k + 512]))
            net = swa
            notes += f"; {n_swa} averaged snapshots"
        val = acc_of(net, xte, yte)
        metric = "test top-1 (36 classes)"
    else:
        try:
            z = np.load(DATA / "kstep.npz")
        except FileNotFoundError as e:
            return finish(run, "blocked", f"data: {e}", notes=notes)
        xall = torch.from_numpy(z["x_train"]).to(dev)
        yall = torch.from_numpy(z["y_train"].astype(np.int64)).to(dev)
        xva, yva = to_x(torch.from_numpy(z["x_val"]).to(dev)), torch.from_numpy(z["y_val"].astype(np.int64)).to(dev)
        lab = split.choice(len(xall), max(2, len(xall) // 10), replace=False)
        xl, yl = xall[lab], yall[lab]
        xu = xall[np.setdiff1d(np.arange(len(xall)), lab)]
        bs = max(2, a.bs // 8)
        ref_net, _ = supervised_seg(xl, yl, a.steps, bs, dev, np.random.default_rng(s + 1))
        ref = seg_eval([ref_net], xva, yva)
        del ref_net
        net = SegNet().to(dev)
        teacher = copy.deepcopy(net)
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
        for step in range(a.steps):
            i = torch.from_numpy(rng.choice(len(xl), bs)).to(dev)
            x, y = to_x(xl[i]), yl[i]
            f = torch.rand(len(x), device=dev) < 0.5
            x, y = torch.where(f[:, None, None, None], x.flip(-1), x), torch.where(f[:, None, None], y.flip(-1), y)
            j = torch.from_numpy(rng.choice(len(xu), 2 * bs)).to(dev)
            ua, ub = to_x(xu[j[:bs]]), to_x(xu[j[bs:]])
            loss = F.cross_entropy(net(x), y, ignore_index=255)
            with torch.no_grad():
                teacher.eval()
                pa, pb = F.softmax(teacher(ua), 1), F.softmax(teacher(ub), 1)
                teacher.train()
            if m == "cutmix_seg":
                box = cutmix_box(bs, ua.shape[2], ua.shape[3], dev, p=1.0)
                xm = ua * (1 - box) + ub * box
                pm = pa * (1 - box) + pb * box
                conf, lbl = pm.max(1)
                ls = F.cross_entropy(net(colour_strong(xm)), lbl, reduction="none")
                loss = loss + (ls * (conf > 0.95).float()).mean()
            else:                                                               # classmix
                la = pa.argmax(1)
                mask = torch.zeros_like(la, dtype=torch.float)
                for k in range(bs):
                    cls = torch.unique(la[k])
                    pick = cls[torch.randperm(len(cls), device=dev)[: max(1, len(cls) // 2)]]
                    mask[k] = torch.isin(la[k], pick).float()
                mk = mask[:, None]
                xm = ua * mk + ub * (1 - mk)
                pm = pa * mk + pb * (1 - mk)
                conf, lbl = pm.max(1)
                wgt = (conf > 0.968).float().mean((1, 2), keepdim=True)
                ls = F.cross_entropy(net(colour_strong(xm)), lbl, reduction="none")
                loss = loss + (ls * wgt).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            ema(teacher, net, 0.99)
            if step % 25 == 0:
                run.log(step, loss=loss.item())
            if run.out_of_time():
                break
        val = seg_eval([net], xva, yva)
        metric = "val mIoU (19 classes)"
        notes += f"; {len(xl)} labelled / {len(xu)} unlabelled frames"
    conv = loss_decreased(run)
    ok = conv and val > ref
    reason = "converged, above the supervised-only reference" if ok else \
        ("no loss decrease" if not conv else "not above the supervised-only reference")
    finish(run, "pass" if ok else "fail", reason, metric, val, ref, notes + f"; {step + 1} steps")


if __name__ == "__main__":
    main()
