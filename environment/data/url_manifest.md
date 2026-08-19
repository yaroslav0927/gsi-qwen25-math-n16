# Public asset URL manifest

Run `prepare_assets.py` before the Harbor image build. These are the complete upstream repositories and immutable revisions used by the task.

| Asset | Upstream URL | Revision |
|---|---|---|
| Qwen2.5-Math-1.5B-Instruct | https://huggingface.co/Qwen/Qwen2.5-Math-1.5B-Instruct | `aafeb0fc6f22cbf0eaeed126eff8be45b0360a35` |
| Qwen2.5-Math-7B-Instruct | https://huggingface.co/Qwen/Qwen2.5-Math-7B-Instruct | `ef9926d75ab1d54532f6a30dd5e760355eb9aa4d` |
| Qwen2.5-Math-PRM-7B | https://huggingface.co/Qwen/Qwen2.5-Math-PRM-7B | `0610740060112df12585d00a1c5f4624d2f59051` |
| MATH-500 | https://huggingface.co/datasets/HuggingFaceH4/MATH-500 | `2cd6fe926f1203a15d19f73c9a329cbe62b806fd` |
| OlympiadBench | https://huggingface.co/datasets/Hothan/OlympiadBench | `91184b52131e7fc9455fef848035173aea8cc01a` |
| Minerva Math | https://huggingface.co/datasets/math-ai/minervamath | `ad41a9f4fe5c12ae951df153543fe408685ad0ed` |

The task image must contain the downloaded assets under `environment/data/`; runtime inference must not fetch them from the network.
