# FunRec Recsys

基于 PyTorch 的电影推荐系统，涵盖离线训练、在线服务、前端展示的全流程实现。默认使用 MovieLens-1M 数据集，也可换用 `synthetic/` 生成的虚构片库（见「数据集」）。

**核心特性**：
- **多路召回**：YouTubeDNN 向量召回 + I2I 相似度召回 + 偏好类目召回，Snake Merge 融合
- **精准排序**：DeepFM 和 FM，可按请求切换
- **冷启动处理**：UCB 类型探索算法，平衡探索与利用
- **多样性重排**：类型/年代连续打散，避免信息茧房
- **完整工程链路**：特征工程 → 模型训练 → 在线服务 → 前端交互


## 功能概览

**前端**：首页推荐、电影详情、搜索、用户认证、个人中心

**离线流水线** (`backend/offline/`)：
- 特征工程 → 召回模型训练（YouTubeDNN）→ 排序模型训练（DeepFM、FM）
- 特征上线（Redis）→ 模型部署（本地目录）

**在线流水线** (`backend/online/`)：
- 冷启动检测 → 多路召回（YouTubeDNN + I2I + 偏好类目）→ 精排（DeepFM 或 FM）→ 重排（打散）→ 结果组装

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
| `preprocess` | [preprocess.py](backend/offline/preprocess.py) | 构建词表、历史序列和负样本，写入 `samples.pt` |
| `train` | [dataset.py](backend/offline/dataset.py)、[train.py](backend/offline/train.py)、[evaluate.py](backend/offline/evaluate.py) | 划分样本、批量训练、评估并保存到 `saved_models/` |
| `ingest` | [redis_ingest.py](backend/offline/redis_ingest.py) | 将画像、历史和类型偏好写入 Redis |
| `deploy` | [deploy.py](backend/offline/deploy.py) | 验证后逐个原子替换 `deployed_models/*.pt` |

模型和样本路径均相对 `FUNREC_PROCESSED_DATA_PATH`。首次使用或数据变更后需要重新运行整个流水线。模型文件自带词表与电影目录，在线进程在下一次调用时自动加载新版本。仅使用可信来源的原始 pickle 数据与模型文件。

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

默认使用 CPU，训练 3 轮，每批 512 行。Apple Silicon 可以指定 `--device mps`。Linux 锁定 CPU 版 PyTorch。已有样本时，在 `backend` 下执行以下命令即可单独重训和发布 FM。

```bash
uv run python -m offline.pipeline --steps train,deploy --models fm --epochs 3
```

- 召回使用最近 10 次历史交互和类型序列预测下一部电影。每名用户最后一个时间点留作评估，报告全片库 Recall@5 和 Recall@10。训练采用均匀负采样和采样校正。
- 精排按全局时间约 8:2 划分训练集和测试集。评分不低于用户此前平均分减 1 的交互作为正样本，无历史时首次交互记为正样本。保留低分交互作为负样本，每个正样本再从当时未交互的电影中随机选至多两部。同一时间戳内的交互互不可见。用于后续样本时，同一时间戳内的电影按原始数字 ID 升序排列，与线上数据库查询一致。
- 精排报告 AUC、LogLoss 和按样本数加权的 GAUC。GAUC 排除只有一种标签的用户。分数用于预测采样数据中的偏好，不能直接解释为真实曝光点击率。

## 切换精排与接入新模型

根目录 `.env` 中的 `RANKING_MODEL=deepfm` 控制默认模型。修改默认值后重启 API，使用 Compose 时重建后端容器。对单次请求，可通过查询参数覆盖默认模型。以下示例需要先完成上面的 Web 服务部署。

```bash
curl -X POST 'http://localhost:8000/api/recommendations/recommend?ranking_model=fm&top_k=10' \
  -H 'Content-Type: application/json' \
  -d '{"user_id":1}'
```

响应中的 `ranking_strategy` 表示实际策略。合并请求与 Redis 历史后，交互过的电影不足 5 部时走冷启动，跳过模型精排。未知模型返回 422。需要精排时，显式指定的模型未部署会返回 503，默认模型文件缺失时保留召回顺序并标记 `fallback`。模型加载或推理出错时直接报错，避免把回退结果纳入模型对比。

接入 OneTrans 等单目标模型时：

1. 在 `backend/recsys/models/ranking/` 中实现 `nn.Module`，构造器接收各字段的词表大小 `sizes` 和嵌入维度 `dim`。将类注册到 [registry.py](backend/recsys/models/registry.py) 的 `RANKERS`。
2. `forward(batch)` 返回形状为 `[B]` 的原始 logits。静态字段见 `recsys/features.py`，每个字段形状为 `[B]`。历史字段 `hist_movie_id`、`hist_genres` 为 `[B, L]`，按从旧到新排列，左侧补 0。用 `batch["hist_movie_id"].ne(0)` 构造有效位置掩码。类型序列是展平后的多值序列，与电影序列不逐位对齐。新增字段时同步更新离线和在线特征构造。
3. 使用 `--steps train,deploy --models <注册名>` 训练发布，重启 API 加载新增代码。[test_ranking.py](backend/tests/test_ranking.py) 中的 `test_sequence_ranker_plugin` 展示了接入流程。多目标任务还需扩展标签、损失、评估及在线分数聚合。
