# FunRec Recsys

基于 PyTorch 的电影推荐系统，涵盖离线训练、在线服务、前端展示的全流程实现。默认使用 MovieLens-1M 数据集，也可换用 `synthetic/` 生成的虚构片库（见「数据集」）。

**核心特性**：
- **多路召回**：YouTubeDNN 向量召回 + I2I 相似度召回 + 偏好类目召回，Snake Merge 融合
- **精准排序**：FM、DeepFM、OneTrans、TokenFormer，可按请求切换
- **冷启动处理**：UCB 类型探索算法，平衡探索与利用
- **多样性重排**：类型/年代连续打散，避免信息茧房
- **完整工程链路**：特征工程 → 模型训练 → 在线服务 → 前端交互


## 功能概览

**前端**：首页推荐、电影详情、搜索、用户认证、个人中心

**离线流水线** (`backend/offline/`)：
- 特征工程 → 召回模型训练（YouTubeDNN）→ 排序模型训练（FM、DeepFM、OneTrans、TokenFormer）
- 特征上线（Redis）→ 模型部署（本地目录）

**在线流水线** (`backend/online/`)：
- 冷启动检测 → 多路召回（YouTubeDNN + I2I + 偏好类目）→ 精排（按请求选择模型）→ 重排（打散）→ 结果组装

**存储**：PostgreSQL（业务数据）、Redis（特征缓存）、Elasticsearch（搜索索引）

## 目录导航

| 目录 | 职责 |
|---|---|
| [backend/app](backend/app/) | FastAPI 路由、业务数据与搜索服务 |
| [backend/recsys](backend/recsys/) | 训练与推理共用的模型、特征编码和权重读写 |
| [backend/offline](backend/offline/) | 从原始数据生成样本，训练、评估、发布模型 |
| [backend/online](backend/online/) | 冷启动、多路召回、精排和重排 |
| [backend/tests](backend/tests/) | 按功能拆分的测试，共享数据和模型准备放在 `conftest.py` |
| [backend/scripts](backend/scripts/) | 初始化数据库和搜索索引 |
| [frontend](frontend/) | 电影推荐 Web 界面 |
| [synthetic](synthetic/) | 合成数据和海报生成工具 |

查模型结构时，先看 [模型注册表](backend/recsys/models/registry.py)，再进入 [召回模型](backend/recsys/models/retrieval/) 或 [精排模型](backend/recsys/models/ranking/)。跟踪运行流程时，从 [离线入口](backend/offline/pipeline.py) 或 [在线入口](backend/online/pipeline.py) 开始。

## 数据集

代码里不写死数据集，换数据就是换数据目录（`.env` 里的 `FUNREC_RAW_DATA_PATH`）。数据目录里的 `dataset.json` 写明代码无法从数据本身推出的几项设定，没有这个文件时按 MovieLens 处理（缺省值见 `backend/app/dataset.py`）：

| 键 | 作用 | MovieLens（缺省） |
|---|---|---|
| `genres` | 类型表：冷启动的降级列表、添加电影的类型勾选 | MovieLens 的 18 个类型 |
| `home_rows` | 首页按类型展示的各行（类型与行标题） | 动作片、喜剧片、剧情片、科幻片 |
| `test_user` | 测试用户的偏好类型与职业 | Sci-Fi、Engineer |
| `imdb` | 有无 IMDb 编号与评分。为 false 时不显示 IMDb 外链和录入栏，首页热门与各类型行按站内评分排序 | true |
| `search_analyzer` | 搜索分词，中文片名用 `cjk` | standard |

`synthetic/` 下的生成器可生成一份虚构片库（中文片名与简介、程序绘制的海报，不含演职员），并一并写出 `dataset.json`，用法见 `synthetic/README.md`。

换数据集后：改 `.env` 里的两个路径，重新执行 `docker compose up --build`（后端在启动时读取一次设定，容器重建后生效），再按「本地运行」第 4 步重新导入数据库、重建搜索索引、运行离线 pipeline。在宿主机上运行的导入、建索引脚本从 `.env` 的 `FUNREC_RAW_DATA_PATH` 找设定文件。

## 本地运行
### 1. 下载数据[funrec-movielens-1m.zip](https://funrec-datasets.s3.eu-west-3.amazonaws.com/funrec-movielens-1m.zip)并且解压，记录数据绝对路径

### 2. 复制.env.example为.env，并设置数据绝对路径`FUNREC_RAW_DATA_PATH`为第一步记录的数据绝对路径。`FUNREC_PROCESSED_DATA_PATH`为处理后的数据的缓存**绝对路径**，自由设置。

登录令牌使用 `SECRET_KEY`。本地未配置时每个进程随机生成密钥，重启后需重新登录。多进程或长期部署请在根目录 `.env` 中设置同一个私有随机值，可用 `openssl rand -hex 32` 生成。

### 3. 运行infra
```bash
docker compose up --build -d
```

### 4. 加载数据
* 安装 [uv 包管理器](https://docs.astral.sh/uv/getting-started/installation/)
* 进入 backend 目录
```bash
cd backend
```

* 同步依赖（Python 3.11，依赖版本见 backend/uv.lock）
```bash
uv sync --python 3.11
```

* 加载数据到数据库
```bash
make ingest-data-to-database
```
此命令会：
1. **重建表结构**：删除并重新创建所有数据库表
2. **导入核心数据**：
   - 用户数据（~6000 用户，含性别、年龄、职业等）
   - 电影数据（~4000 部电影，含类型、年份、IMDb 评分等）
   - 评分数据（~100 万条用户-电影评分记录）
3. **导入 IMDb 元数据**：演员、导演、编剧、别名等
4. **计算统计信息**：基于评分数据更新每部电影的平均分和评分数
5. **创建测试用户**：`test@funrec.com` / `test123456`（管理员权限，偏好类型取自数据集设定，MovieLens 下为 Sci-Fi）

* 索引电影到 Elasticsearch（支持搜索功能）
```bash
make index-movies-to-elasticsearch
```
此命令会：
1. 连接 Elasticsearch 并重建索引（分词方式取自数据集设定）
2. 从 PostgreSQL 读取所有电影数据
3. 批量写入 Elasticsearch（含标题、类型、年份、评分等字段）
4. 完成后即可使用前端搜索功能

* 运行离线 pipeline（特征处理、模型训练、部署上线）
```bash
make run-offline-pipeline
```
命令依次执行共享特征预处理、模型训练、Redis 写入和模型发布。默认更新数据集中的用户，保留 Redis 其他键。切换数据集时应使用独立的缓存目录和 Redis 数据库。

| 离线步骤 | 文件 | 作用 |
|---|---|---|
| `preprocess` | [preprocess.py](backend/offline/preprocess.py) | 构建词表、历史序列和评分标签，写入 `samples.pt` |
| `train` | [dataset.py](backend/offline/dataset.py)、[train.py](backend/offline/train.py)、[evaluate.py](backend/offline/evaluate.py) | 划分样本、[负采样](backend/offline/sampling.py)、批量训练、评估并保存到 `saved_models/` |
| `ingest` | [redis_ingest.py](backend/offline/redis_ingest.py) | 将画像、历史和类型偏好写入 Redis |
| `deploy` | [deploy.py](backend/offline/deploy.py) | 校验数据指纹、特征版本、时间边界、标签规则及历史窗口，原子切换 `deployed_models/current` |

模型和样本路径均相对 `FUNREC_PROCESSED_DATA_PATH`。首次使用或数据变更后需要重新运行整个流水线。模型文件自带词表与电影目录，在线进程在下一次调用时自动加载新版本。每个请求固定使用同一版本目录。并发发布以文件锁串行执行，权重含 NaN 或无穷值时中止发布。单独发布会保留同版本的其他模型，不兼容时须整组重训发布。旧目录保留给在途请求，可在旧进程和请求退出后清理。仅使用可信来源的原始 pickle 数据与模型文件。

### 5. 检查服务是否正常运行

* 检查后端
```bash
curl http://localhost:8000/health
```

* elasticsearch
```bash
curl http://localhost:9200
```

* 检查数据库
```bash
docker exec -it funrec-postgres pg_isready -U funrec
```

### 6. 访问前端
```bash
http://localhost:3000
```
测试用户
- Email: test@funrec.com
- Password: test123456


## 测试

```bash
cd backend
uv sync --python 3.11 --extra dev
make test
```

## 单独运行推荐算法

在仓库根目录执行以下命令，使用自带合成数据训练全部模型。无需启动数据库、Redis 或搜索服务。示例将数据写入仓库下的 `tmp/quick`，不会更新正式部署的模型。

```bash
cd backend
uv sync --frozen --python 3.11
export FUNREC_RAW_DATA_PATH="$PWD/../tmp/quick/raw"
export FUNREC_PROCESSED_DATA_PATH="$PWD/../tmp/quick/processed"
uv run python ../synthetic/generate.py --preset quick --out "$FUNREC_RAW_DATA_PATH"
uv run python -m offline.pipeline --steps preprocess,train,deploy
```

默认使用 CPU，训练 3 轮，每批 128 行。Apple Silicon 可以指定 `--device mps`。Linux 锁定 CPU 版 PyTorch。已有样本时，在 `backend` 下执行以下命令即可单独重训和发布 FM。

```bash
uv run python -m offline.pipeline --steps train,deploy --models fm --epochs 3
```

## 精排样本与离线评估

预处理只保存评分事件、标签和历史，采样在训练时执行。**首次升级请运行 `uv run python -m offline.pipeline --steps preprocess,train,deploy`**，旧版样本和散放的模型文件不再使用。若历史评分更新曾清空搜索索引中的类型或年份，请从已有数据库重建电影索引，无需重置数据库。之后更换采样策略、数量和随机种子可直接复用样本。

### 切换负采样

在 `backend/` 下运行。第一条命令使用混合采样调参，只评估验证集。确定配置后，第二条命令重训并报告验证和测试结果，不更新线上模型。

```bash
uv run python -m offline.pipeline --steps preprocess,train --models fm deepfm \
  --negative-sampling mixed --negatives 4 --validation-only

uv run python -m offline.pipeline --steps train --models fm deepfm onetrans tokenformer \
  --negative-sampling mixed --negatives 4 --eval-negative-sampling random \
  --eval-negatives 2 --candidate-size 50 --seed 42
```

| `--negative-sampling` | 训练负例来源 |
|---|---|
| `random`（默认） | 从此前已有评分的电影中均匀抽取 |
| `popularity` | 按此前评分次数加权抽取 |
| `category` | 从包含正样本首个类型的电影中抽取 |
| `hard` | 从前序时间块训练的 YouTubeDNN 召回结果中抽取 |
| `mixed` | 按困难、随机、困难、热门的顺序循环。每 4 个名额中困难占 2 个 |

每个正样本最多补 `--negatives` 个不同的负例，默认 2。验证与测试独立使用 `--eval-negative-sampling` 和 `--eval-negatives`，默认随机抽取 2 个。数量为 0 时只保留评分事件。专用候选不足时改用均匀抽样，片库不足则少取。报告记录实际来源。未交互电影仅作弱负例，未来可能被喜欢。

### 时间边界与标签

- 按原始评分事件的全局时间约 70% / 15% / 15% 切分训练、验证、测试，至少需要三个不同时间戳。同一时间戳整组划入同一区间。用户历史只包含严格更早的事件，后续按时间、电影数字 ID 升序读取。
- 评分采用 1–10 分制。正例阈值为 `max(7, 此前平均分 - 1)`，首评阈值为 7。保留所有低评分负例。采样排除该用户此前及同一时间戳的全部交互，不查看未来是否观看。
- 训练集最多分五个连续时间块。独立 CPU 版 YouTubeDNN 在每块采样结束后才增量训练一轮，首块无模型时使用随机负例。候选来源限定为此前已出现的电影。挖掘模型与部署模型分开，避免读入训练时间不明的权重。
- 评估固定训练期片库、热门度和挖掘模型。历史按事件时间滚动更新，包括此前已发生的验证或测试交互。用户档案和电影属性视为静态数据。训练种子不改变评估抽样或召回候选。
- 单独训练的 `retrieval` 使用同一时间边界，在有历史的事件上预测下一部电影，报告 Recall@5 和 Recall@10。检索只覆盖有训练支持的电影，过滤完整历史，未召回目标仍计入分母。它在训练片库中使用均匀负采样与采样校正，独立于上述精排策略。

### 查看结果

每次训练覆盖 `FUNREC_PROCESSED_DATA_PATH/metrics.json`，记录配置、样本构成和各模型指标。精排按验证集已评分事件的 LogLoss 选择最佳轮次。调参使用 `--validation-only`，选定方案后再评估测试集。

- `observed` 只统计已评分电影。`sampled` 额外计入采样负例。两者分别报告 AUC、按有效用户样本数加权的 GAUC 和 LogLoss。单类用户不计入 GAUC，无法定义的指标为 `null`。热门度基线按训练期评分次数打分，不计算 LogLoss。
- `ranking` 按用户和时间戳合并正例，在固定 YouTubeDNN 候选上比较精排与热门度排序。默认最多 50 部，过滤完整历史，不强行放入正例。报告候选覆盖率 `candidate_recall`、Recall@10 和 NDCG@10，按有正例的请求平均，未召回的正例也计入分母。
- `warm` 和 `cold` 分别报告训练期出现过和未出现过的用户在真实评分上的样本数与 AUC。各模型将未训练的用户字段、电影 ID、类型、年份和成人标记映射为 0，分组和过滤仍使用原始身份。
- 可用 `uv run python -m offline.pipeline --steps train --models retrieval fm deepfm onetrans tokenformer --replay` 增加多路回放。用本轮召回模型、I2I 和类型偏好合并候选，精排取前 20 后打散。历史不足 5 部时走冷启动。报告候选覆盖率、Recall@10、Recall@20 和 NDCG@10。回放用训练期统计模拟搜索，不接入实时索引、人工偏好和管理员新片。
- 评分数据缺少曝光日志，不能据此推断真实点击率。比较不同训练策略时保持评估策略、候选数和数据版本一致。

## 切换精排与接入新模型

四种模型共用时间切分、采样标签和单目标二分类损失。FM 和 DeepFM 使用静态字段。两个序列模型额外使用历史电影 ID，通过同一电影目录取出首个类型、成人标记和年份，历史和候选电影共用字段嵌入。

| 注册名 | 精排方式 |
|---|---|
| `fm` | 一阶特征与二阶交叉 |
| `deepfm` | FM 加深度网络，默认策略 |
| `onetrans` | [OneTrans](https://arxiv.org/abs/2510.26104) 采用三层混合因果注意力。历史共享 QKV 和 FFN，用户各字段和目标电影各自使用独立参数。前两层保留最近一半历史查询，最后一层只计算用户字段与目标电影的查询。每层使用该层全部有效历史作为键和值。 |
| `tokenformer` | [TokenFormer](https://arxiv.org/abs/2604.13737) 使用 RoPE、门控注意力和 SwiGLU。两层全局因果注意力后丢弃用户字段，依次使用 32、16 的滑动窗口，读取目标电影位置。 |

参考 [UniRank](https://github.com/salmon1802/UniRank/tree/v0.7.2/model_zoo)，两个模型均使用 64 维 Token 和 4 个注意力头。这里采用 PyTorch SDPA 和显式掩码，未实现跨请求 KV 缓存或稀疏滑窗算子。长序列会增加显存和计算开销。

在 `backend/` 下训练并发布四种精排模型，保留已部署的召回模型。

```bash
uv run python -m offline.pipeline --steps preprocess,train,deploy \
  --models fm deepfm onetrans tokenformer --history-length 50
```

`--history-length` 仅在预处理时生效，默认 50。仅运行 `train,deploy` 时沿用已有样本的窗口长度。较短的窗口可能无法充分体现滑窗差异。每个模型按自身检查点中的窗口长度截取最近的历史。

根目录 `.env` 中的 `RANKING_MODEL=deepfm` 控制默认模型。修改默认值后重启 API，使用 Compose 时重建后端容器。对单次请求，可通过查询参数覆盖默认模型。以下示例需要先完成上面的 Web 服务部署。

```bash
curl -X POST 'http://localhost:8000/api/recommendations/recommend?ranking_model=onetrans&top_k=10' \
  -H 'Content-Type: application/json' \
  -d '{"hist_movie_ids":[1,2,3,4,5]}'
```

匿名请求可携带历史和偏好。登录请求应发送 `Authorization: Bearer <token>`，身份从令牌读取。匿名指定用户返回 401，指定其他用户返回 403。登录用户以数据库当前有效评分为准，改分和删分后刷新 Redis，离线导入只更新独立快照。按最近 10 次评分统计前三个类型，频次相同时优先最近出现的类型。

响应中的 `ranking_strategy` 表示实际策略。合并请求与数据库历史去重后，交互过的电影不足 5 部时走冷启动，跳过模型精排。有评分反馈才启用 UCB。管理员新录入且尚无评分的电影最多占候选的 5%（向下取整，至少一个名额，最多 10 部）。重排同时考虑首个类型和年代，尽量避免连续超过两部，不丢弃候选。未知模型返回 422。需要精排时，显式指定的模型未部署会返回 503，默认模型文件缺失时保留召回顺序并标记 `fallback`。模型加载或推理出错时直接报错，避免把回退结果纳入模型对比。

接入其他单目标模型时，按以下步骤操作。

1. 在 `backend/recsys/models/ranking/` 中实现 `nn.Module`，构造器接收各字段的词表大小 `sizes` 和嵌入维度 `dim`。将类注册到 [registry.py](backend/recsys/models/registry.py) 的 `RANKERS`。
2. `forward(batch)` 返回形状为 `[B]` 的原始 logits。静态字段见 `recsys/features.py`，每个字段形状为 `[B]`。历史字段 `hist_movie_id` 的形状为 `[B, L]`，按从旧到新排列，左侧补 0。用 `batch["hist_movie_id"].ne(0)` 构造有效位置掩码。展平的 `hist_genres` 仅供召回使用。精排按电影 ID 从 `schema["items"]` 读取对应属性。新增字段时同步更新离线和在线特征构造。
3. 使用 `--steps train,deploy --models <注册名>` 训练发布，重启 API 加载新增代码。[test_ranking.py](backend/tests/test_ranking.py) 中的 `test_sequence_ranker_plugin` 展示了接入流程。多目标任务还需扩展标签、损失、评估及在线分数聚合。
