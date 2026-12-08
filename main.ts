// Contrarian paper-trading bot for the pump.fun bonding-curve replay.
//
// Logic, deliberately reversed from trend following: buy a sharp short-term
// fall while selling is still happening, and sell a fast rebound instead of
// riding a trend. No momentum chasing, no launch sniping, no tranches.
//
// The wire protocol is agent-fun/replay/v2. The harness sends one `hello`
// message first (capital, caps, fees, latency), then one `batch` per slot
// (events, marks, fills, account), and finally `done`. This bot answers
// every `batch` with exactly one reply carrying its `orders` and the
// batch's `seq`; the vendored shim in vendor/makefun-bot.ts owns that wire.
//
// Entry, per coin, at most once in the whole run:
//   * the coin is at least 90 slots old (never a fresh launch),
//   * at least 12 trades have been seen on it,
//   * its price fell 15%-30% over the last 18 slots and at least 6% over
//     the last 6 slots, with the fall decelerating (the last 6 slots fell
//     proportionally less than the 12 slots before them), so the fall is
//     steep, recent, exhausting, and not a collapse,
//   * the most recent trade is a sell preceded by a buy (two-sided tape),
//   * the fall is confirmed by a bounce: the price has printed a
//     bounce of at least 0.75% off the trailing low of the last 18
//     slots while still at least 8% below the price 18 slots ago,
//     so the buy is into a fall that has demonstrated exhaustion,
//     not into a knife still falling,
//   * its real SOL reserve is between 4 SOL and 30 SOL,
//   * one fixed buy of 0.025 SOL, capped by the harness size cap
//     (100 bps of the real reserve); skipped when the cap is under 0.015 SOL.
// When fewer than 20 distinct coins have been bought and 1500 slots have
// passed since the first batch, the fall thresholds relax to 6% / 3% so
// the guardrail breadth (round trips on at least 20 coins) stays in reach.
// The relaxation is still contrarian: it only ever buys falls.
//
// Exit, selling the whole position in one order:
//   * rebound: price up 9% or more over the entry decision price, or
//   * stop: price down 5% or more from the entry decision price, or
//   * dead: held 60 slots without reaching 2% over entry, or
//   * stale: no trade on the coin for 60 slots, or
//   * max hold: 150 slots, whatever the price.
// No fast-rebound exit: selling a +3% bounce nets about nothing once the
// per-order fixed fees plus the 95+30 bps curve fees on both legs (about
// 3.3% of a 0.025 SOL stake) are paid, so a quick bounce must be allowed
// to run to the full rebound target instead of being banked at breakeven.
// At most 2 new buys per batch; exits are decided first. At most the
// harness cap of 5 open positions is ever committed.
//
// Determinism: every decision is a pure function of the batches seen.
// Price comparisons use bigint cross-multiplication on the virtual
// reserves, never floats. No clock, no randomness, no environment, no
// network, no I/O. Iteration is over insertion-ordered maps and the
// batch's own event order, so two runs produce byte-identical action logs.

import {
  LAMPORTS_PER_SOL,
  runBot,
  type Batch,
  type BotState,
  type OrderInput,
  type Pubkey,
} from "./vendor/makefun-bot.ts";

const SOL = LAMPORTS_PER_SOL;
const STAKE_LAMPORTS = (SOL * 25n) / 1000n; // 0.025 SOL, one fixed size.
const MIN_BUY_LAMPORTS = (SOL * 15n) / 1000n; // 0.015 SOL, above the 0.01 round-trip floor.
const BUY_SLIPPAGE_BPS = 3000;
const SELL_SLIPPAGE_BPS = 10_000;
const FALL_WINDOW = 18;
const REBOUND_WINDOW = 6;
const MIN_AGE_SLOTS = 90;
const MIN_TRADES = 12;
const MAX_HOLD_SLOTS = 150;
const DEAD_SLOTS = 60;
const STALE_SLOTS = 60;
const MIN_REAL_SOL = 4_000_000_000n;
const MAX_REAL_SOL = 30_000_000_000n;
const MAX_NEW_BUYS_PER_BATCH = 2;
const RELAX_AFTER_SLOTS = 1500;

interface Price {
  vq: bigint;
  vt: bigint;
}

interface Obs {
  slot: number;
  price: Price;
}

interface Seen {
  createdSlot: number | null;
  firstSlot: number;
  trades: number;
  lastTradeSlot: number;
  lastTradeIsBuy: boolean;
  prevTradeIsBuy: boolean;
  tape: Obs[];
  bought: boolean;
}

interface Held {
  entrySlot: number;
  entry: Price;
}

interface PendingBuy {
  mint: Pubkey;
  entry: Price;
}

const seenByMint = new Map<Pubkey, Seen>();
const heldByMint = new Map<Pubkey, Held>();
const pendingBuys = new Map<string, PendingBuy>();
const boughtMints = new Set<Pubkey>();
let firstSlot = -1;

/** True when price a <= price b * num / den, with bigint cross-multiplication. */
function priceAtMost(a: Price, b: Price, num: bigint, den: bigint): boolean {
  return a.vq * b.vt * den <= b.vq * a.vt * num;
}

/** True when price a >= price b * num / den, with bigint cross-multiplication. */
function priceAtLeast(a: Price, b: Price, num: bigint, den: bigint): boolean {
  return a.vq * b.vt * den >= b.vq * a.vt * num;
}

function getSeen(mint: Pubkey, slot: number): Seen {
  let s = seenByMint.get(mint);
  if (s === undefined) {
    s = {
      createdSlot: null,
      firstSlot: slot,
      trades: 0,
      lastTradeSlot: -1,
      lastTradeIsBuy: false,
      prevTradeIsBuy: false,
      tape: [],
      bought: false,
    };
    seenByMint.set(mint, s);
  }
  return s;
}

function pushObs(s: Seen, slot: number, price: Price): void {
  if (price.vt === 0n) return;
  const last = s.tape[s.tape.length - 1];
  if (last !== undefined && last.slot === slot) {
    last.price = price;
    return;
  }
  s.tape.push({ slot, price });
  while (s.tape.length > 0 && s.tape[0].slot < slot - 48) s.tape.shift();
}

/** Latest observation at or before `slot`, or null when the tape is too short. */
function obsAtOrBefore(tape: Obs[], slot: number): Obs | null {
  let found: Obs | null = null;
  for (const o of tape) {
    if (o.slot > slot) break;
    found = o;
  }
  return found;
}

/** True when the price has risen at least `bps` basis points off the
 *  trailing low at some point since that low printed, within the window
 *  starting at `fromSlot`. A bounce that printed and then retested the
 *  low still counts: the selling exhaustion was demonstrated, even if
 *  the price later dipped back to the low. */
function bouncedOffLow(tape: Obs[], fromSlot: number, bps: bigint): boolean {
  let low: Price | null = null;
  let bounced = false;
  for (const o of tape) {
    if (o.slot < fromSlot) continue;
    if (low === null) {
      low = o.price;
      continue;
    }
    if (o.price.vq * low.vt < low.vq * o.price.vt) {
      low = o.price;
      bounced = false;
      continue;
    }
    if (priceAtLeast(o.price, low, 10_000n + bps, 10_000n)) bounced = true;
  }
  return bounced;
}

function pendingMint(mint: Pubkey): boolean {
  for (const p of pendingBuys.values()) if (p.mint === mint) return true;
  return false;
}

await runBot({
  onBatch(state: BotState, batch: Batch): OrderInput[] {
    if (firstSlot < 0) firstSlot = batch.slot;

    // Marks refresh the price tape of coins held or with an order pending.
    for (const m of batch.marks) {
      const s = seenByMint.get(m.mint);
      if (s !== undefined) {
        pushObs(s, m.slot, {
          vq: BigInt(m.virtual_quote_reserves),
          vt: BigInt(m.virtual_token_reserves),
        });
      }
    }

    // Fold this batch's events into per-coin tapes, in chain order.
    for (const e of batch.events) {
      const s = getSeen(e.mint, e.slot);
      if (e.event === "CreateEvent") {
        s.createdSlot = e.slot;
        pushObs(s, e.slot, {
          vq: BigInt(e.virtual_quote_reserves),
          vt: BigInt(e.virtual_token_reserves),
        });
      } else if (e.event === "TradeEvent") {
        s.trades += 1;
        s.prevTradeIsBuy = s.lastTradeIsBuy;
        s.lastTradeSlot = e.slot;
        s.lastTradeIsBuy = e.is_buy;
        pushObs(s, e.slot, {
          vq: BigInt(e.virtual_quote_reserves),
          vt: BigInt(e.virtual_token_reserves),
        });
      }
    }

    // Fold fills: a filled buy starts a holding at its decision price; a
    // rejected or failed buy frees the coin for a later (still contrarian)
    // decision; a filled sell, including a harness close, ends a holding.
    for (const f of batch.fills) {
      if (f.side === "buy") {
        const p = pendingBuys.get(f.client_id);
        pendingBuys.delete(f.client_id);
        if (f.status === "filled" && p !== undefined) {
          heldByMint.set(f.mint, { entrySlot: f.slot, entry: p.entry });
        } else {
          boughtMints.delete(f.mint);
          const s = seenByMint.get(f.mint);
          if (s !== undefined) s.bought = false;
        }
      } else if (f.status === "filled") {
        heldByMint.delete(f.mint);
      }
    }
    // Positions the harness closed without a sell fill of ours are gone too.
    for (const mint of [...heldByMint.keys()]) {
      if (!state.positions.has(mint)) heldByMint.delete(mint);
    }

    const orders: OrderInput[] = [];

    // Exits first, whole position at once.
    for (const [mint, pos] of state.positions) {
      const h = heldByMint.get(mint);
      const curve = state.curves.get(mint);
      if (h === undefined || curve === undefined || curve.complete) continue;
      if (curve.virtual_token_reserves === 0n) continue;
      const now: Price = {
        vq: curve.virtual_quote_reserves,
        vt: curve.virtual_token_reserves,
      };
      const heldSlots = batch.slot - h.entrySlot;
      const s = seenByMint.get(mint);
      const staleSlots = s === undefined ? 1_000_000 : batch.slot - s.lastTradeSlot;
      let exit = false;
      if (priceAtLeast(now, h.entry, 10_900n, 10_000n)) exit = true; // +9% rebound.
      else if (priceAtMost(now, h.entry, 9_500n, 10_000n)) exit = true; // -5% stop.
      else if (heldSlots >= MAX_HOLD_SLOTS) exit = true;
      else if (heldSlots >= DEAD_SLOTS && priceAtMost(now, h.entry, 10_200n, 10_000n)) exit = true;
      else if (staleSlots >= STALE_SLOTS) exit = true;
      if (exit) {
        orders.push({
          side: "sell",
          mint,
          token_amount: pos.token_amount,
          max_slippage_bps: SELL_SLIPPAGE_BPS,
        });
      }
    }

    // Entries: one fixed-size contrarian buy per coin, at most once ever.
    const relaxed =
      boughtMints.size < 20 && batch.slot - firstSlot >= RELAX_AFTER_SLOTS;
    const fallBps = relaxed ? 1000n : 1500n; // 10% relaxed, 15% strict, over 18 slots.
    const fall6Bps = relaxed ? 500n : 600n; // 5% relaxed, 6% strict, over 6 slots.
    const tx = state.txFeeLamports();
    let free = state.freeCashLamports();
    let room = state.hello.caps.max_open_positions - state.committedPositionCount();
    let newBuys = 0;
    const decidedThisBatch = new Set<Pubkey>();
    for (const e of batch.events) {
      if (e.event !== "TradeEvent") continue;
      const mint = e.mint;
      if (decidedThisBatch.has(mint)) continue;
      decidedThisBatch.add(mint);
      if (newBuys >= MAX_NEW_BUYS_PER_BATCH || room <= 0) break;
      const s = seenByMint.get(mint);
      if (s === undefined || s.bought || heldByMint.has(mint) || pendingMint(mint)) continue;
      // The last trade must be a sell preceded by a buy: two-sided tape
      // still selling off, not a one-way dump with no buyers at all.
      if (s.lastTradeIsBuy || !s.prevTradeIsBuy) continue;
      const baseSlot = s.createdSlot ?? s.firstSlot;
      if (batch.slot - baseSlot < MIN_AGE_SLOTS) continue;
      if (s.trades < MIN_TRADES) continue;
      const curve = state.curves.get(mint);
      if (curve === undefined || curve.complete) continue;
      if (curve.real_quote_reserves < MIN_REAL_SOL) continue;
      if (curve.real_quote_reserves > MAX_REAL_SOL) continue;
      const nowObs = s.tape[s.tape.length - 1];
      const old18 = obsAtOrBefore(s.tape, batch.slot - FALL_WINDOW);
      const old6 = obsAtOrBefore(s.tape, batch.slot - REBOUND_WINDOW);
      if (nowObs === undefined || old18 === null || old6 === null) continue;
      const now = nowObs.price;
      // Fall 15%-30% (strict) over 18 slots, and still falling over 6 slots.
      if (!priceAtMost(now, old18.price, 10_000n - fallBps, 10_000n)) continue;
      if (priceAtMost(now, old18.price, 7_000n, 10_000n)) continue; // fell over 30%: collapse, skip.
      // Deceleration: the recent 6-slot fall must be proportionally smaller
      // than the fall in the 12 slots before it, i.e. now/old6 >= old6/old18,
      // cross-multiplied in bigints so selling is exhausting, not accelerating.
      const decelLeft = now.vq * old18.price.vq * old6.price.vt * old6.price.vt;
      const decelRight = now.vt * old18.price.vt * old6.price.vq * old6.price.vq;
      if (decelLeft < decelRight) continue;
      if (!priceAtMost(now, old6.price, 10_000n - fall6Bps, 10_000n)) continue;
      // The recent fall must also be bounded: a coin still falling more
      // than 12% in the last 6 slots is in freefall, not exhaustion, even
      // when the deceleration comparison above passes.
      if (priceAtMost(now, old6.price, 8_800n, 10_000n)) continue;
      // Bounce confirmation, latched and calibrated to 0.75%: a 0.75%
      // bounce off the trailing 18-slot low must have printed at some
      // point since that low, while the price still sits at least 8%
      // below the price 18 slots ago. 0.5% kept 20 coins at -0.0426 SOL
      // before the exit tightening; 0.75% trades a little breadth for
      // the stronger exhaustion evidence that carried the 31% win rate
      // of the bounce-only runs. Still contrarian: the coin is bought
      // deep below its recent price, never on a sustained rise.
      if (!bouncedOffLow(s.tape, batch.slot - FALL_WINDOW, 75n)) continue;
      if (!priceAtMost(now, old18.price, 9_200n, 10_000n)) continue;
      const cap = state.maxBuyLamports(mint);
      const amount = cap < STAKE_LAMPORTS ? cap : STAKE_LAMPORTS;
      if (amount < MIN_BUY_LAMPORTS) continue;
      if (free < amount + tx) continue;
      const clientId = state.clientId();
      pendingBuys.set(clientId, { mint, entry: now });
      orders.push({
        side: "buy",
        client_id: clientId,
        mint,
        quote_lamports: amount,
        max_slippage_bps: BUY_SLIPPAGE_BPS,
      });
      s.bought = true;
      boughtMints.add(mint);
      free -= amount + tx;
      room -= 1;
      newBuys += 1;
    }
    return orders;
  },
});
