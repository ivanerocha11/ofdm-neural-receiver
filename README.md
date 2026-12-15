# ofdm-neural-receiver

An OFDM link simulator in Python, built from first principles, comparing
classical pilot-based channel estimation with a neural receiver.

Each notebook adds one idea, derives the theory in markdown, and checks the
simulation against it.

## Notebooks

| | Notebook | Topic |
|---|---|---|
| ✓ | `01_circular_convolution` | Why a cyclic prefix makes a multipath channel look circular to the DFT |
| ✓ | `02_qpsk_awgn` | QPSK in Gaussian noise: simulated bit error rate against theory |
| ✓ | `03_ofdm_awgn` | The OFDM transmitter and receiver, and the cost of the prefix |
| | `04` | Multipath channels with known channel state |
| | `05` | Channel estimation from pilots |
| | `06` | A neural receiver, compared with classical estimation |

## Structure

- `src/ofdm/`: modulation, channel models, metrics, and OFDM
- `tests/`: pytest suite for everything in `src`
- `notebooks/`: the derivations and experiments

## Running it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
```

Requires Python 3.10 or newer.