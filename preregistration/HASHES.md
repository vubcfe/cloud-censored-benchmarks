# Hashes of the analysis plan

SHA-256, computed when each text was written and before the analysis it describes was run
(the hash of the post hoc Addendum 11 was computed afterwards). Times are UTC+7.

| Text | Written | SHA-256 |
|---|---|---|
| `PREREG_PILOT.md`, frozen part (up to "## Addendum 1") | 2026-12-10 15:04:49 | `7868ba80dc38fecd4189c60462c120b464ba54d094e8fb4f5587b2533077fd0e` |
| … with Addendum 1 | 2026-12-10 15:10:27 | `8332cf96619df6c4d20f4fcc240f127119c917c6b53eb880e18af3b5f0a9d12b` |
| … with Addendum 2 | 2026-12-10 15:16:49 | `7b927f8c800a5a36fe811b115c9966b59727573140b45f773543b01ca97d9b29` |
| … with Addendum 3 (whole file) | 2026-12-10 16:07:02 | `11a25245b1a4201d49e0bbf729a0c9dff4d03c14b375dec4d2029dd4d0705ba9` |
| `PREREG_ADDENDUM4_LADDER.md` | 2026-12-10 18:42:04 | `4b0ebc3a592cd3e6c712e1f4687acd1a9aa685f9817756f1d9c0d5aaee216328` |
| `PREREG_ADDENDUM5_REARRANGE.md` | 2026-12-10 19:50:47 | `3777189dcffc9040b4fa793b0cdb58269aa7d7d488674a06920d59f3665484c3` |
| `PREREG_ADDENDUM6_LADDER_CI.md` (original text) | 2026-12-11 05:41:52 | `0757b863c5603391ec9dc7b3f2cae9fbbbc43f9a85895dff32e6d5b4e697ee17` |
| `PREREG_ADDENDUM7_WITHIN.md` | 2026-12-11 05:53:17 | `3dece780e1a9013d66c6ae7a422ca97cea22f146cf4614a5ac0d5bbf15e18c61` |
| `PREREG_ADDENDUM8_METRIC.md` (original text) | 2026-12-11 06:02:17 | `1feadf7bf9284f519a864326d99247cb9707935b976ac773c6da933ebe12dbb4` |
| `PREREG_ADDENDUM9_LST.md` | 2026-12-11 10:09:10 | `6c7d04ddc265955b8fca06cc7c6c94b2cf3ac815be7cea82ae7eaf9025c62022` |
| `PREREG_ADDENDUM10_ADJUSTED.md` | 2026-12-11 10:25:03 | `6b072091502c49bf5842e3fc74b2388f738689bb19fa3223acbdc51211f776a1` |
| `ADDENDUM11_POSTHOC.md` | 2026-12-11 10:29:59 | `3d6f1d4170fe6a4f0fbbc94b506c2ae73493727ac86880983677880fc77a183a` |
| `ADDENDUM12_CHECKS.md` | 2026-12-11 10:55:46 | `ea714ae5bdc8c927465b55d06d81a47e66c8d4718f07fa518f2906ae7b430972` |
| `ADDENDUM13_IMPLANT_LST.md` | 2026-12-11 10:57:00 | `102a393032654b6c5a1f53af2f9e9f04afe3e1a5bb552fc56184248319d7f9d1` |

`python3 check_hashes.py` recomputes them. The hashes were stored locally and were not deposited with a third party at the
time of writing.

**Addenda 6 and 8 are edited in one place each.** The opening sentence lists what had been seen before the addendum was
written; the words that describe internal feedback on the draft are replaced by text in square brackets. Nothing else
differs. The hashes above are those of the original texts, so these two files do not reproduce them.

The plan and the addenda call the machine used for inference by its local name (`aitlab`).
