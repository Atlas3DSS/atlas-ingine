# Qwen4-35B-A3B — third-party validation (live HTTP, 3x V100)

Captured 2026-12-04T07:16:19Z from an independent Google Colab VM (host `37ba56b08293`, public IP `136.86.253.30`), not the author's machine, against the public OpenAI-compatible endpoint used for the Strata Qwen4 bring-up (PR Niko1221/Strata#7774).

The endpoint keeps no prompts or answers (ZDR). These logs were recorded client-side by the independent client and are shared here with the full request and response.

## 1. Exact prompt (no system prompt)

**Run A — code**
```text
Write a Python function fib(n) that returns the nth Fibonacci number iteratively, with a docstring and a short example. Output only the code.
```

**Run B — reasoning**
```text
A farmer has 17 sheep. All but 9 run away. How many are left? Explain your reasoning step by step.
```

No `system` message was sent; the served model's chat template is applied by the endpoint.

## 2. Model, quant, backend, sampling

- Model: **Qwen4-35B-A3B**, UD-Q4_K_M (35B MoE, 3B active), text only
- Backend: **Strata 0.1.73**, CUDA 12.6, `sm_70`, 3x Tesla V100-PCIE-16GB, layer split 12,28, 16 slots, int8 KV, MTP drafter
- Run A: `reasoning_effort: off`, temp 0, top_p 1, top_k 1
- Run B: `reasoning_effort: high`, temp 0.7, top_p 0.95, top_k 20

`top_p`/`top_k` are the explicit request values shown; nothing was left to server defaults.

## 3. Token split

| Run | Prompt | Thinking | Final answer | Total completion | finish_reason |
| --- | ---: | ---: | ---: | ---: | --- |
| A code | 53 | 0 | 196 | 196 | `stop` |
| B reasoning | 50 | 31 | 295 | 326 | `stop` |

## 4. Raw output

Full text: [`raw-code.txt`](raw-code.txt), [`raw-reasoning.txt`](raw-reasoning.txt); every field and the engine timings are in [`colab-validation.json`](colab-validation.json).

**Run A**
```python
```python
def fib(n):
    """Return the nth Fibonacci number (0-indexed).

    Args:
        n: The index in the Fibonacci sequence (n >= 0).

    Returns:
        The nth Fibonacci number.

    Raises:
        ValueError: If n is negative.

    Example:
        >>> fib(0)
        0
        >>> fib(1)
        1
        >>> fib(10)
        55
    """
    if n < 0:
        raise ValueError("n must be a non-negative integer")
    if n == 0:
        return 0
    if n == 1:
        return 1
    a, b = 0, 1
    for _ in range(2, n + 1):
        a, b = b, a + b
    return b
```
```

**Run B — thinking**
```text
The classic riddle: "All but 9 run away" means 9 remain. Answer: 9.

Explain step by step.
```

**Run B — answer**
```text
## Answer: 9 sheep

### Step-by-step reasoning

**Step 1: Identify what the question is really asking.**
We start with 17 sheep and want to know how many remain after some run away.

**Step 2: Parse the phrase "all but 9 run away."**
This is the tricky part. The phrase "all but X" means "everything except X." So the sentence says:

> All of the sheep run away, **except** 9 of them.

**Step 3: Determine which group is which.**
- Sheep that ran away: 17 − 9 = 8
- Sheep that stayed: 9

**Step 4: Answer the question.**
The question asks how many are *left* — that is, the ones that did **not** run away. That's the 9.

### Why people get this wrong

The most common mistake is to see "17" and "9" and immediately compute 17 − 9 = 8, assuming the 9 is the number that ran away. But the sentence structure makes "9" the exception — the group that *stayed*.

Another way to see it: if 8 were left, the sentence would have to read "all but 8 run away," or more plainly, "8 ran away." The wording deliberately hides the answer inside the question itself.
```

## Bonus: timings

| Run | Wall (client) | Prefill | Decode | Drafts accepted |
| --- | ---: | ---: | ---: | ---: |
| A code | 1.994 s | 132.3 tok/s | 169.4 tok/s | 134/191 |
| B reasoning | 3.0 s | 275.9 tok/s | 131.9 tok/s | 194/407 |

## Scope

This is model-level third-party validation of the Qwen4-35B-A3B endpoint. The serving backend here is Strata, not `atlas-ingine`; it is included as an independent reference run, not as an atlas-ingine benchmark.
