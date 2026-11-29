from __future__ import annotations

import logging
from typing import TYPE_CHECKING, List

import numpy as np
import tqdm

from sglang.srt.disaggregation.utils import FAKE_BOOTSTRAP_HOST
from sglang.srt.managers.io_struct import GenerateReqInput

if TYPE_CHECKING:
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

logger = logging.getLogger(__file__)
V1_GATE_BUDGET_S = 150.0  # the whole V1 boot gate; over it -> muse_mixed 0
P0_BUDGET_S = 30.0  # the P0 vote's boot chat (typical 8-12 s)

_warmup_registry = {}


def warmup(name: str):
    def decorator(fn):
        _warmup_registry[name] = fn
        return fn

    return decorator


async def execute_warmups(
    disaggregation_mode: str,
    warmup_names: List[str],
    tokenizer_manager: TokenizerManager,
):
    for warmup_name in warmup_names:
        if warmup_name not in _warmup_registry:
            logger.warning(f"Could not find custom warmup {warmup_name}")
            continue
        logger.info(f"Running warmup {warmup_name}")
        await _warmup_registry[warmup_name](disaggregation_mode, tokenizer_manager)


@warmup("whisper_autodetect")
async def whisper_autodetect(
    disaggregation_mode: str, tokenizer_manager: TokenizerManager
):
    """Pre-compile the xgrammar FSM for both Whisper auto-detect regexes.

    The first request that uses each structured-generation regex incurs a
    ~15-20s compilation cost. xgrammar caches compiled grammars by the
    exact regex string, so we warm both the notimestamps and timestamps
    variants here — otherwise the first ``language=None +
    timestamp_granularities`` request would still pay the full spike.
    """
    # A short silent audio encoded as base64 WAV (0.1s, 16kHz, mono) —
    # soundfile produces the WAV header + PCM data from a list of floats.
    import base64
    import io

    import soundfile as sf

    from sglang.srt.entrypoints.openai.transcription_adapters.whisper import (
        FUSED_AUTODETECT_FLAG,
        WHISPER_AUTODETECT_REGEX,
        WHISPER_AUTODETECT_TS_REGEX,
    )

    sr, dur = 16000, 0.1
    n = int(sr * dur)
    buf = io.BytesIO()
    sf.write(buf, [0.0] * n, sr, format="WAV")
    audio_b64 = base64.b64encode(buf.getvalue()).decode()
    audio_data_uri = f"data:audio/wav;base64,{audio_b64}"

    for variant_name, regex in (
        ("notimestamps", WHISPER_AUTODETECT_REGEX),
        ("timestamps", WHISPER_AUTODETECT_TS_REGEX),
    ):
        logger.info(
            "Compiling Whisper auto-detect regex FSM (%s, one-time, ~15-20s)...",
            variant_name,
        )
        req = GenerateReqInput(
            text="",
            audio_data=audio_data_uri,
            sampling_params={
                "max_new_tokens": 4,
                "temperature": 0,
                "regex": regex,
                "skip_special_tokens": False,
                "spaces_between_special_tokens": False,
                FUSED_AUTODETECT_FLAG: True,
            },
            modalities=["audio"],
        )
        # PD prefill servers assert req.bootstrap_room is not None in the
        # default follow_bootstrap_room scheduler; the fake values match
        # what the voice_chat warmup uses for the same reason.
        if disaggregation_mode != "null":
            req.bootstrap_room = 0
            req.bootstrap_host = FAKE_BOOTSTRAP_HOST
        # Drain the generator so the FSM is fully installed and any
        # downstream exception surfaces instead of being swallowed after
        # the first yield.
        async for _ in tokenizer_manager.generate_request(req, None):
            pass
    logger.info("Whisper auto-detect regex FSMs compiled.")


@warmup("voice_chat")
async def voice_chat(disaggregation_mode: str, tokenizer_manager: TokenizerManager):
    # this warms up the fused_moe triton kernels and caches them
    # if we don't do this we break real time inference for voice chat
    for i in tqdm.trange(1, 512):
        size = i * 4
        generate_req_input = GenerateReqInput(
            input_ids=(np.random.randint(2**16, size=[size])).tolist(),
            sampling_params={
                "max_new_tokens": 30,
                "temperature": 0.8,
                "stop_token_ids": [1],
                "min_p": 0.0,
            },
        )
        if disaggregation_mode != "null":
            generate_req_input.bootstrap_room = 0
            generate_req_input.bootstrap_host = FAKE_BOOTSTRAP_HOST

        await tokenizer_manager.generate_request(generate_req_input, None).__anext__()


@warmup("prefill_shapes")
async def prefill_shapes(disaggregation_mode: str, tokenizer_manager: TokenizerManager):
    """Warmup Triton kernels across a wide range of prefill seq_lens (up to 32K).

    Uses power-of-2 sizes plus intermediate points to cover the shape space
    that fused_moe, attention extend, and other Triton kernels may encounter.
    """
    page_size = 64
    sizes = set()
    base = 64
    while base <= 32768:
        sizes.add(base)
        mid = base * 3 // 2
        mid = (mid + page_size - 1) // page_size * page_size
        if mid <= 32768:
            sizes.add(mid)
        base *= 2
    sizes = sorted(sizes)

    for size in tqdm.tqdm(sizes, desc="Warmup prefill shapes (up to 32K)"):
        generate_req_input = GenerateReqInput(
            input_ids=(np.random.randint(2**16, size=[size])).tolist(),
            sampling_params={
                "max_new_tokens": 1,
                "temperature": 0.0,
            },
        )
        if disaggregation_mode != "null":
            generate_req_input.bootstrap_room = 0
            generate_req_input.bootstrap_host = FAKE_BOOTSTRAP_HOST

        await tokenizer_manager.generate_request(generate_req_input, None).__anext__()
def spec_check_verdict(out, top, max_gap=4.5):
    gaps = [(b - lp, i) for i, ((lp, b, bid), t) in enumerate(zip(top, out)) if bid != t]
    worst = max((g for g, _ in gaps), default=0.0)
    return len(top) == len(out) and worst <= max_gap, worst, len(gaps), len(out), [i for _, i in gaps]
def spec_check_total(res, max_ties=0.08):
    ties, n = sum(r[2] for r in res), sum(r[3] for r in res)
    ok = all(r[0] for r in res) and ties <= max(2, max_ties * n)
    return ok, max(r[1] for r in res), ties, " ".join(f"{'ok' if r[0] else 'BAD'}/{r[1]:.2f}/{r[2]}/{r[3]}" for r in res)
@warmup("muse_spec_check")
async def muse_spec_check(disaggregation_mode: str, tokenizer_manager: TokenizerManager):
    import asyncio
    import time
    from sglang.srt.managers.io_struct import SetInternalStateReq
    args = tokenizer_manager.server_args
    if disaggregation_mode != "null" or str(args.speculative_algorithm).upper() != "DFLASH":
        return
    t0, rng = time.monotonic(), np.random.default_rng(0)
    ids = lambda n: rng.integers(1000, 30000, size=n).tolist()
    from sglang.srt.layers.muse_spark import muse_spark_gen as mg
    G, gsrc = mg.from_bags()  # probe / gate constants from this config (== today's on the judged one); any error -> today's
    logger.info("Muse gen: %s |end", mg.line(G, gsrc))
    bt = lambda st: logger.info("Muse boot: %s ok %.0fs |end", st, time.monotonic() - t0)  # noqa: E731 - how far boot got (a cut log)
    bt("gen")
    async def gen(p, n, lp=None, **kw):
        r = GenerateReqInput(input_ids=p, sampling_params={"max_new_tokens": n, "temperature": 0.0, **kw}, **(lp or {}))
        return await tokenizer_manager.generate_request(r, None).__anext__()
    async def fl():
        for _ in range(30):
            if getattr(await asyncio.wait_for(tokenizer_manager.flush_cache(), 5), "success", False):
                return True
            await asyncio.sleep(0.1)
        return False

    async def check(p, n, fresh=False):
        o = await gen(p, n)
        out = o["output_ids"]
        if not out:
            return out, (True, 0.0, 0, 0)
        if fresh and not await fl():
            logger.info("Muse spec self-test: cache flush refused, probe skipped")
            return out, (True, 0.0, 0, 0)
        m = (await gen(p + out, 1, lp=dict(return_logprob=True, logprob_start_len=len(p) - 1, top_logprobs_num=1)))["meta_info"]
        top = zip(m["input_token_logprobs"][-len(out):], m["input_top_logprobs"][-len(out):])
        return out, spec_check_verdict(out, [(t[0], b[0][0], b[0][1]) for t, b in top])
    span = ids(400)
    a = ids(2000) + span + ids(50) + span + ids(50) + span[:200]
    warn = {"done": False}
    async def probes():
        out, r = await check(a, 400)
        long_p = ids(16384) + span[:100]
        long_out, r_long = await check(long_p, 300)
        res = [r, r_long, (await check(a + out + ids(200), 300, True))[1],
               (await check(long_p + long_out + ids(200), 300, True))[1]]
        cut = next((i for i in range(9, len(out)) if out.index(out[i]) == i and 0 < i % 8 < 7), None)
        if cut is not None:
            st = (await gen(a, 400, stop_token_ids=[out[cut]]))["output_ids"]
            res.append((st == out[: len(st)] and len(st) in (cut, cut + 1), 0.0, 0, 0))
        if not warn["done"]:
            warn["done"], warn["d0"] = True, time.monotonic()
            gs = lambda: tokenizer_manager.get_internal_state()
            try:
                from sglang.srt.entrypoints.openai import parallel_prompt_encode as ppe
                tk, pr, ck = tokenizer_manager.tokenizer, [{"role": "user", "content": "x"}], {"return_dict": False}
                kw = {"add_special_tokens": False} if len(tk.encode("")) > 0 else {}
                ct = lambda m, t: tk.apply_chat_template(m, tokenize=t, add_generation_prompt=True, **ck)
                lossy = list(tk.encode(ct(pr, False), **kw)) != list(ct(pr, True))
                kw = {"add_special_tokens": False} if lossy else kw
                plan, msgs, ms, eq = ppe._plan_for(tk) is not None, [{"role": "user", "content": tk.decode(ids(9000))}], [], True
                for _ in range(3):
                    msgs += [{"role": "assistant", "content": tk.decode(ids(600))}, {"role": "user", "content": tk.decode(ids(300))}]
                    r = ct(msgs, False)
                    t = time.monotonic()
                    got = ppe.parallel_prompt_encode(tk, r, kw)
                    ms.append(1e3 * (time.monotonic() - t))
                    eq &= list(got) == list(ct(msgs, True) if lossy else tk.encode(r, **kw))
                if not eq:
                    ppe._turn_checks[1] = False
                ppe._lossy_ok[0] = lossy and eq
                warn["tok"] = (f"on/{ms[-1]:.0f}ms" if plan and eq and ppe._turn_checks[1] else
                               "off:" + ("plan" if not plan else "ids"))
                (logger.info if eq else logger.warning)(
                    "Muse tokcache: split=special lossy=%s plan=%s ids_equal=%s cache_on=%s parallel=%s ms=%s |end",
                    ("T/cached" if eq else "T/stock") if lossy else "F", plan, eq, ppe._turn_checks[1], ppe._parallel_ok,
                    "/".join(f"{x:.0f}" for x in ms))
            except Exception as e:
                logger.warning("Muse tokcache: ERROR %s", type(e).__name__)
            ln = []
            PH, sent = [], {}
            try:
                P, md = ids(80000), lambda v: sorted(v)[len(v) // 2]

                async def gq():  # internal state + the later-turn phase stamps it carries (T2's muse_phase)
                    r = await asyncio.wait_for(gs(), 5)
                    PH.extend(r[0].get("muse_ph") or [])
                    return r

                async def tg(p, c, lp=None):  # one later turn, client-side send / out stamps keyed by rid
                    s = time.perf_counter()
                    o = await gen(p, 1, lp)
                    rid = (o.get("meta_info") or {}).get("id")
                    if rid is not None:
                        sent.setdefault(c, {})[rid] = (s, time.perf_counter())
                    return o

                safe = bool((await gq())[0].get("muse_p1g"))

                async def run(k, nd, n=G["rows"]):  # k later turns at once (eager: the only path now), per-arrival ms
                    await gq()
                    await asyncio.wait_for(asyncio.gather(*[tg(P + ids(n), c) for _ in range(k)]), 30)
                    await asyncio.sleep(0.2)
                    X = [x for x in (await gq())[0].get("muse_dw") or [] if x[1] > G["filt"]]
                    if not X or nd and max(x[3] for x in X) <= 0:
                        return None
                    return sum(max(x[3], 0) if nd else max(x[0], x[2]) for x in X) / k

                async def e_only(k, nd):  # 4 reps (both A / B row lengths), median ms per arrival
                    e = [v for v in [await run(k, nd, G["ab"][i % 2]) for i in range(4)] if v is not None]
                    return f"E{md(e):.0f}" if e else "n/a"

                if not await fl():
                    raise RuntimeError("flush")
                await asyncio.wait_for(gen(P, 1), 30)
                for c, nd in enumerate(G["legs"]):  # pack-cost data (T6): a lone later turn vs the hold's pack, eager, per class
                    bg = asyncio.ensure_future(asyncio.gather(*[gen(P + ids(16), 4000, ignore_eos=True) for _ in range(nd)])) if nd else None
                    try:
                        if nd:
                            await asyncio.sleep(1.5)
                        ln.append(f"c{c} {await e_only(1, nd)}")
                        ln.append(f"p{c} {await e_only(G['pack'] if nd >= G['cap'] else 2, nd)}")
                    finally:
                        if bg is not None:
                            tokenizer_manager.abort_request(abort_all=True)
                            try:
                                await asyncio.wait_for(bg, 30)
                            except Exception:
                                pass
            except Exception as e:
                ln.append(f"ERROR {type(e).__name__}")
                tokenizer_manager.abort_request(abort_all=True)
            finally:
                if True:  # the eager-only pack-cost line (A0 / D2 replay classes deleted)
                    logger.info("Muse a0: %s p1g=%d |end", " ".join(ln), int(locals().get("safe", 0)))
                    try:
                        mp = __import__("sglang.srt.managers.muse_phase", fromlist=["line"]) if PH else None
                        for c, d in sent.items() if PH else ():
                            logger.info("Muse ph c%s: %s |end", c, mp.line(d, PH))
                    except Exception as e:
                        logger.warning("Muse ph: ERROR %s", type(e).__name__)
                    try:
                        await asyncio.wait_for(tokenizer_manager.flush_cache(), 5)
                    except Exception:
                        pass
        warn["diag"] = warn.get("diag") or time.monotonic() - warn.get("d0", time.monotonic())
        return spec_check_total(res)
    try:
        level, (ok, gap, ties, per) = 0, await probes()
        bt("probes")
    except Exception:
        logger.warning("Muse spec self-test raised; proposers off (level 2)", exc_info=True)
        await tokenizer_manager.set_internal_state(SetInternalStateReq(server_args={"muse_spec_safe": 2}))
        return
    while not ok and level < 2:
        logger.warning("Muse spec self-test FAIL at level %d (max gap %.3f, %d ties) [%s]", level, gap, ties, per)
        level = level + 1 if time.monotonic() - t0 - warn.get("diag", 0) < 20 else 2
        await tokenizer_manager.set_internal_state(SetInternalStateReq(server_args={"muse_spec_safe": level}))
        if level == 2 and time.monotonic() - t0 - warn.get("diag", 0) >= 20:
            break
        try:
            ok, gap, ties, per = await probes()
        except Exception:
            logger.warning("Muse spec self-test raised at level %d; proposers off (level 2)", level, exc_info=True)
            await tokenizer_manager.set_internal_state(SetInternalStateReq(server_args={"muse_spec_safe": 2}))
            return
    try:  # V1 boot gate: decoders' verify blocks ride each prefill step only if this proves lossless AND faster on this box
        mx = lambda v: asyncio.wait_for(tokenizer_manager.set_internal_state(SetInternalStateReq(server_args={"muse_mixed": v})), 5)  # noqa: E731
        gsm = lambda: asyncio.wait_for(tokenizer_manager.get_internal_state(), 5)  # noqa: E731
        st0 = (await gsm())[0].get("muse_spec_mixed") or {}
        if not st0.get("mixed"):
            raise RuntimeError("no --enable-mixed-chunk")
        tg = time.perf_counter()
        await mx([1, 0, 1 << 30, 1 << 30, 0])  # open for the gate's own legs (V1 starts fail-closed); burst riders never
        mxo = lambda on: mx([1, 0, 1 << 30, 1 << 30, 0] if on else 0)  # noqa: E731 - a leg's ON re-opens (0 closes); burst bit 0
        bud = lambda c: asyncio.wait_for(c, max(0.001, V1_GATE_BUDGET_S - (time.perf_counter() - tg)))  # noqa: E731
        U = [ids(2000) for _ in range(4)]

        async def ident(on):  # 4 greedy users x 256 tokens; a 20k prefill arrives mid-stream (a forced mixed step when on)
            await mxo(on)
            t = [asyncio.ensure_future(gen(u, 256, ignore_eos=True)) for u in U]  # still decoding when the prefill lands
            await asyncio.sleep(0.3)
            await asyncio.wait_for(gen(ids(20000), 1), 60)
            o = await asyncio.wait_for(asyncio.gather(*t), 60)
            return [x["output_ids"] for x in o], [(x.get("meta_info") or {}).get("spec_accept_length") for x in o]

        await bud(asyncio.gather(*[gen(u, 1) for u in U]))  # U cached before BOTH identity passes (one path)
        (o0, e0), (o1, e1) = await bud(ident(0)), await bud(ident(1))
        P8 = ids(8000)
        await asyncio.wait_for(gen(P8, 1), 60)

        async def ident_small(on):  # the replay path: 4 greedy users + an ~800-token later turn on a cached prefix (<= 2,048 rows)
            await mxo(on)
            n0 = len(((await gsm())[0].get("muse_spec_mixed") or {}).get("ph") or [])
            t = [asyncio.ensure_future(gen(u, 256, ignore_eos=True)) for u in U]  # still decoding when the prefill lands
            await asyncio.sleep(0.3)
            await asyncio.wait_for(gen(P8 + ids(800), 1), 60)
            o = [x["output_ids"] for x in await asyncio.wait_for(asyncio.gather(*t), 60)]
            ph = (((await gsm())[0].get("muse_spec_mixed") or {}).get("ph") or [])[n0:]
            return o, any(x[5] for x in ph if x[3] * 8 + x[4] <= G["rows_cap"])  # THIS step replayed (rank 0's record)

        (s0, _), (s1, rep) = await bud(ident_small(0)), await bud(ident_small(1))  # ident(1) used ~2 V1 records (20k = 2 chunks)
        P8b = ids(8000)
        await bud(gen(P8b, 1))

        async def ident_multi(on):  # 2 concurrent later turns + 4 decoders in one step: the eager multi-prefill mixed route (V1R6 fix 1)
            await mxo(on)
            a0 = ((await gsm())[0].get("muse_spec_mixed") or {}).get("active", 0)
            t = [asyncio.ensure_future(gen(u, 256, ignore_eos=True)) for u in U]  # still decoding when the prefill lands
            await asyncio.sleep(0.3)
            await asyncio.wait_for(asyncio.gather(gen(P8 + ids(800), 1), gen(P8b + ids(800), 1)), 60)
            o = [x["output_ids"] for x in await asyncio.wait_for(asyncio.gather(*t), 60)]
            return o, ((await gsm())[0].get("muse_spec_mixed") or {}).get("active", 0) > a0

        (q0, _), (q1, multi) = await bud(ident_multi(0)), await bud(ident_multi(1))
        UW = [ids(512) for _ in range(G["cap"])]
        await bud(asyncio.gather(*[gen(u, 1) for u in UW]))  # cached before BOTH passes (one path)

        async def ident_wide(on):  # serving's rider shape (T6 #6): cap decoders + one later turn on the cached 8k prefix
            await mxo(on)
            n0 = len(((await gsm())[0].get("muse_spec_mixed") or {}).get("ph") or [])
            t = [asyncio.ensure_future(gen(u, 256, ignore_eos=True)) for u in UW]
            await asyncio.sleep(0.3)
            await asyncio.wait_for(gen(P8 + ids(800), 1), 60)
            o = [x["output_ids"] for x in await asyncio.wait_for(asyncio.gather(*t), 60)]
            ph = (((await gsm())[0].get("muse_spec_mixed") or {}).get("ph") or [])[n0:]
            return o, any(x[5] for x in ph if x[3] * 8 + x[4] <= G["rows_cap"])

        (w0, _), (w1, rep16) = await bud(ident_wide(0)), await bud(ident_wide(1))
        same = o0 == o1 and s0 == s1 and q0 == q1 and w0 == w1
        bt("v1-ident")
        acc = all(a is None or b is None or abs(a - b) <= 0.1 * max(a, 1e-6) for a, b in zip(e0, e1))
        act = ((await gsm())[0].get("muse_spec_mixed") or {}).get("active", 0) > st0.get("active", 0)

        async def leg(on):  # equal work both ways: 16 decoders x 300 tokens + 4 later turns on a cached 80k prefix
            await mxo(on)
            P = ids(80000)
            t0 = time.perf_counter()
            bg = [asyncio.ensure_future(gen(ids(512), 300, ignore_eos=True)) for _ in range(G["cap"])]
            await asyncio.sleep(0.5)
            await asyncio.wait_for(gen(P, 1), 120)  # the 80k prefix cached first (its prefill is the same in both legs)
            tt = 0.0
            for _ in range(4):
                s = time.perf_counter()
                await asyncio.wait_for(gen(P + ids(G["ab"][0]), 1), 30)
                tt += time.perf_counter() - s
            await asyncio.wait_for(asyncio.gather(*bg), 120)
            await asyncio.wait_for(tokenizer_manager.flush_cache(), 5)
            return time.perf_counter() - t0, tt

        r, n_leg = {}, len(((await gsm())[0].get("muse_spec_mixed") or {}).get("ph") or [])
        for on in (0, 1, 1, 0):
            w, tt = await bud(leg(on))
            r.setdefault((0, on), []).append((w, tt))
        m = {k: [sum(x[i] for x in v) / len(v) for i in (0, 1)] for k, v in r.items()}
        bt("v1-legs")
        later_ok = m[(0, 1)][0] <= m[(0, 0)][0] and m[(0, 1)][1] <= m[(0, 0)][1]
        ph = ((await gsm())[0].get("muse_spec_mixed") or {}).get("ph") or []
        go_l = same and acc and act and rep and later_ok  # later-turn replay mixing (multi: logged, its identity is in `same`)
        go_b = 0  # burst-chunk riders dropped (x_d8g2): the least-tested serving path never runs
        go = go_l
        rr = [x[3] * 8 + x[4] for x in ph[n_leg:] if x[5] and x[3] * 8 + x[4] <= G["rows_cap"]]  # rows the LATER legs replayed
        lo, hi = (min(rr), max(rr)) if rr else (0, -1)
        for small in (1, 0):  # later-turn mixed steps (<= 2,048 tokens) vs burst-chunk ones: median draft / target / post ms + replayed share
            q = [x for x in ph if (x[3] * 8 + x[4] <= G["rows_cap"]) == bool(small)]
            if q:
                logger.info("Muse v1-phase %s: n %d draft %.1f target %.1f post %.1f replay %d/%d |end", "later" if small else "burst", len(q),
                            *[sorted(x[i] for x in q)[len(q) // 2] for i in range(3)], sum(x[5] for x in q), len(q))
        await mx([1, lo if go_l else 0, hi if go_l else -1, G["cap"], int(go_b)] if go else 0)  # rows (later on) + cap + burst
        fb = ",".join(f"{k}:{v}" for k, v in (((await gsm())[0].get("muse_spec_mixed") or {}).get("fallbacks") or {}).items())[:60] or "-"
        logger.info("Muse v1-gate: same=%d acc=%d act=%d rep=%d rep16=%d multi=%d lmix=%d bmix=%d "
                    "t=%.0fs replay %d-%d mix_bs<=%d later %.2f/%.2f s ttft %.2f/%.2f fb=%s -> %s |end",
                    same, acc, act, rep, rep16, multi, go_l, go_b, time.perf_counter() - tg, lo, hi, G["cap"],
                    m[(0, 1)][0], m[(0, 0)][0], m[(0, 1)][1], m[(0, 0)][1], fb, "MIXED ON" if go else "off")
    except Exception as e:
        logger.warning("Muse v1-gate: off (%s) |end", type(e).__name__)
        tokenizer_manager.abort_request(abort_all=True)
        for _ in range(2):  # retried once: a gate raise + a lost broadcast must not leave a leg's open range
            try:
                await asyncio.wait_for(tokenizer_manager.set_internal_state(SetInternalStateReq(server_args={"muse_mixed": 0})), 5)
                break
            except Exception:
                pass
    bt("v1-gate")
    try:  # P0 vote: a real 4-turn code-edit chat (rids 'muse-p0-*' recorded + scored exactly in dflash_ngram) decides the P5 wrap
        import inspect
        from sglang.srt.managers import scheduler as _s
        tk, ns = tokenizer_manager.tokenizer, time.monotonic_ns()

        async def p0_chat():
            ms = [{"role": "user", "content": "Here is a file:\n" + inspect.getsource(_s)[:12000] + "\nRename the variables in "
                   "get_next_batch_to_run for clarity; return the whole function."}]
            for t in range(6):
                q = tk.apply_chat_template(ms, tokenize=True, add_generation_prompt=True, return_dict=False)
                o = await gen(list(q), 400, {"rid": f"muse-p0-{'fh'[t > 0]}{t}-{ns}"})
                ms += [{"role": "assistant", "content": tk.decode(o["output_ids"])}, {"role": "user", "content": "Now do the next function too."}]

        t0 = time.perf_counter()
        left = lambda r=0.0: max(1.0, P0_BUDGET_S - r - (time.perf_counter() - t0))  # noqa: E731 - ONE budget for chat + score + read
        try:
            await asyncio.wait_for(p0_chat(), left(8.0))  # the chat stops early enough for the score request + the read
        finally:  # always end the tournament (the score request stops recording and runs the vote; no score -> WRAP stays 0)
            await asyncio.wait_for(gen(ids(8), 1, {"rid": f"muse-p0-score-{ns}"}), left(3.0))
        x = (await asyncio.wait_for(tokenizer_manager.get_internal_state(), left()))[0].get("muse_xray") or {}
        logger.info("Muse p0: %s |end", str(x.get("accept-tourney", "n/a"))[:400])
    except Exception as e:
        logger.warning("Muse p0: ERROR %s |end", type(e).__name__)
        tokenizer_manager.abort_request(abort_all=True)
    bt("p0")
    try:
        from sglang.srt.entrypoints import http_server as hs
        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
        u = lambda i: f"def f{i}(x):\n    return x * {i} + {i % 7}\n"
        n, t = 74000 // len(tokenizer_manager.tokenizer.encode(u(1000))), time.monotonic()
        r = await asyncio.wait_for(hs.app.state.openai_serving_chat.handle_request(ChatCompletionRequest(
            model=tokenizer_manager.served_model_name, max_tokens=1, temperature=0, messages=[
                {"role": "system", "content": "Code."},
                {"role": "user", "content": "".join(map(u, range(n)))}]), None), 30)
        logger.info("Muse first-turn: %s %s %.0f |end", type(r).__name__,
                    getattr(getattr(r, "usage", None), "prompt_tokens", "?"), 1e3 * (time.monotonic() - t))
    except Exception as e:
        logger.warning("Muse first-turn: ERROR %s", type(e).__name__)
        tokenizer_manager.abort_request(abort_all=True)
    bt("first-turn")
    try:
        await asyncio.sleep(0.3)
        await asyncio.wait_for(tokenizer_manager.set_internal_state(SetInternalStateReq(server_args={"muse_extend_probe": 4})), 5)
    except Exception:
        pass
    try:
        st_ = (await asyncio.wait_for(tokenizer_manager.get_internal_state(), 5))[0]
        warn["xr"], warn["fb"] = st_.get("muse_xray") or {}, (st_.get("muse_spec_mixed") or {}).get("fallbacks") or {}
    except Exception as e:
        logger.warning("Muse X-ray end: ERROR %s", type(e).__name__)
    logger.info("Muse spec self-test %s, proposers off level %d, max gap %.3f, %d ties, %.1f s [%s]",
                "PASS" if ok else "FAIL", level, gap, ties, time.monotonic() - t0, per)
    try:
        import re
        import zlib
        x = warn.get("xr") or {}
        f = lambda k: str(x.get(k) or "?")
        n = lambda k: re.findall(r"\d+(?:\.\d+)?", f(k)) or ["?"]
        sp = re.match(r"on .*? rs=(\S+)", f("prefill-sp"))
        sp = "on/rs" + {"on": "1", "off": "0"}.get(sp.group(1), sp.group(1)[:3]) if sp else f("prefill-sp").split()[0][:8]
        p1 = {"on": "ok", "off": "off"}.get(f("p1-w1").split()[0], f("p1-w1").split()[0][:5])
        logger.info("Muse chunk-wall: %s |end", f("chunk-wall")[:300])
        logger.info("%s", (f"Muse gates: sp={sp} deq={f('prefill-deq').split()[0][:4]} p1={p1}/t{n('p1-trips')[0]} "
                           f"p1m={n('prefill-plans')[0]} b1={n('prefill-b1')[0] if 'M>=' in f('prefill-b1') else 'off'} "
                           f"attn={f('attn').split()[0][:6]} "
                           f"ap={zlib.crc32(f('attn-plan').encode()) & 0xffff:04x} spec=L{level} eager={n('eager-mem')[0]} "
                           f"tok={warn.get('tok', '?')} fb={','.join(f'{k}:{v}' for k, v in warn.get('fb', {}).items())[:60] or '-'} |end")[:260])
    except Exception as e:
        logger.warning("Muse gates: ERROR %s |end", type(e).__name__)
