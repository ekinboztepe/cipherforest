# Security model

What cipherforest protects, under which assumptions, and what it does not. The
numbers come from [experiments/RESULTS.md](experiments/RESULTS.md).

## Parties

- **Model owner** trains the model and exports `server.zip` and `client.json`.
- **Server** holds `server.zip`, which contains the thresholds and SHAP tables, and
  runs the circuit on ciphertexts.
- **Client** holds `client.json` and the secret key, encrypts its input, and
  decrypts the result.

## What each party learns

| | learns | does not learn |
|---|---|---|
| Server | that a request came, its size, the time it took (the same for every input), the evaluation keys | the input, the prediction, the explanation |
| Client | the decrypted output; from `client.json` the quantiser edges, the features the model uses, the scale and base value | the thresholds and tables, directly |

The edges are per-feature quantiles of the training data unless the owner chose
otherwise, so `client.json` reveals the marginal distribution of each feature. For a
categorical feature it lists the categories seen in training and, for every split on
it, which categories go which way, since the client computes those bits itself. That
grouping reflects the model's target statistics per category; a client could learn it
anyway with one query per category, so keeping it in the server would cost bootstraps
and protect nothing.

**The client learns the model from its answers.** With the edges known, a copy of
the prediction and SHAP outputs takes about 700 to 2200 queries, and of the
prediction alone about 1000 to 2500. Those figures are for a 3-tree model. The
recommended CatBoost model (depth 4, 30 trees) is much harder to copy exactly: 65K
to 262K queries to match its answers on 99% of real inputs, even for an attacker handed
the model's structure. Its decisions
are not: that attacker agrees with 99% of them after 16K to 65K queries, and an
approve/decline attacker with about 97% after 20K (see "Copying the CatBoost
model" in RESULTS.md). An approve/decline answer slows copying down but does not
stop it (see "Label-only answers"). Output noise makes
an exact copy dearer, but none of the defences we measured stops a copy that agrees with
99% of decisions at an acceptable cost. Deploy as if every
client can copy the model; the server can count requests per evaluation key,
and that budget is the lever that remains. `BudgetedServer` enforces one; it holds
only as well as keys are tied to real accounts, since a fresh key pair is a fresh
budget.

## Assumptions

- **Semi-honest server.** It runs the circuit it was given. A server that runs a
  different circuit can return wrong answers, and nothing here detects that.
- **The client keeps its secret key and does not report decryptions to the server.**
  TFHE decryption can fail with small probability, and an attacker who sees which
  decryptions failed learns about the key (IND-CPA^D attacks). Here only the client
  decrypts, so the server never sees a failure. If a deployment sends decrypted
  answers back to the server, treat that as a different threat model.
- **No circuit privacy.** Homomorphic encryption protects the client's data, not the
  server's function: the noise in a returned ciphertext can depend on the circuit that
  produced it. Hiding that takes a dedicated technique
  ([Kluczniak, 2024](https://doi.org/10.62056/av11c3w9p)), which is not applied here. The
  thresholds and tables are not sent to the client, but nothing proves that a client who
  analyses ciphertext noise learns nothing about them. We have not measured this.
- **Concrete's parameters are sound.** Concrete picks the lattice parameters for
  128-bit security. We use them as they come and have not re-estimated them.

## Failure probability

Every programmable bootstrap can return a wrong value with small probability.
`compile_model` uses `cipherforest.SAFE` by default: `p_error = 2^-40` per bootstrap,
as in Concrete-ML. With Concrete's own default (about 1e-5 per lookup) a request
of a few hundred lookups decrypts wrong about once in 300 to 3000 times, and we
saw 2 wrong answers in 6806 requests. With `SAFE` we saw none in 7500.

To read the real figure for a compiled circuit:

```python
compiled = compile_model(model)
feedback = compiled.circuit.server._library.get_program_compilation_feedback()
print(feedback.global_p_error)  # chance that one request is wrong
```

In Concrete 2.10 `circuit.global_p_error` returns the per-lookup value, not this one.

## Side channels

- **Timing.** The circuit has no data-dependent branches: the same comparisons and
  lookups run for every input, so server time does not depend on the input. It does
  vary between runs and machines (see RESULTS.md).
- **Memory access.** Each lookup is a blind rotation over the whole table, not an
  indexed read, so which leaf an input reaches does not change the access pattern.
- **Output width.** Outputs are hinted to the width the model guarantees, so no
  input can wrap around a narrower width chosen from the inputset.

## Out of scope

- A malicious server, and checking that it ran the right circuit.
- Fault injection and other physical attacks on the server.
- Membership inference from SHAP values; published attacks exist and were not
  measured here.
- Anything Concrete itself gets wrong.

## Licence of the backend

Concrete is BSD-3-Clause-Clear, which grants no patent rights, and Zama states
that commercial use needs its patent licence. cipherforest itself is Apache-2.0.

## Reporting

Please open an issue on GitHub. For anything that should not be public first, say
so in the issue without details and we will arrange another channel.
