# UniLab Sphinx Documentation

UniLab 的文档源码全部在这里，采用**双语平行结构**——`source/en/` 是英文版，
`source/zh_CN/` 是中文版，`adr/`、`api_reference/`、`glossary.md`、`changelog.md`、
`_static/` 共享。两语言使用相同的编号顶层结构，但不要求每个页面路径严格 1:1 镜像。

CI 在 push to `main` 时用 sphinx-multiversion 构建 Sphinx,通过 deploy key 推到独立仓
[`unilabsim/UniLab-doc`](https://github.com/unilabsim/UniLab-doc) 的 `gh-pages` 分支,
由 GitHub Pages 发布到 <https://unilabsim.github.io/UniLab-doc/>。站点按版本目录发布
(当前仅 `main/`),根路径重定向到 `main/`。

## 目录结构

```
docs/sphinx/
├── AGENTS.md                 ← agent 写文档时必读
├── README.md                 ← 本文件;build / deploy / 目录结构
├── Makefile                  ← html / live / strict 三档构建
├── requirements.txt          ← Sphinx + 扩展依赖,不含 unilab 本身
└── source/
    ├── conf.py               ← Sphinx 配置
    ├── index.md              ← 根 redirect → en/0-index.html
    │
    ├── _static/              ← 共享:CSS / 图片 / 视频 / teaser
    ├── _templates/           ← 共享:侧栏与 autosummary 模板
    ├── adr/                  ← 共享:ADR(中英共用,中文为主)
    ├── api_reference/        ← 共享:autodoc 驱动(英文,从 src/ docstring 拉)
    ├── glossary.md           ← 共享:术语表
    ├── changelog.md          ← 共享
    │
    ├── en/                   ← 英文版
    │   ├── 0-index.md        ← 英文站根
    │   ├── 1-getting_started/
    │   ├── 2-user_guide/
    │   ├── 3-deployment/
    │   ├── 4-developer_guide/
    │   ├── 5-reference/      ← 共享资源的语言本地 wrapper
    │   └── 6-how_to/
    │
    └── zh_CN/                ← 中文版
        ├── 0-index.md        ← 中文站根
        ├── 1-getting_started/
        ├── 2-user_guide/
        ├── 3-deployment/
        ├── 4-developer_guide/
        ├── 5-reference/      ← 共享资源的语言本地 wrapper
        └── 6-how_to/
```

URL 模式：`/`（重定向到 `main/en/0-index.html`）、`/main/en/...`、
`/main/zh_CN/...`；历史版本在 `/<tag>/en/...`（如 `/v1.5.0/en/...`）。
站点按版本目录发布。语言切换器优先使用同路径页面；路径不镜像时使用 `conf.py`
的 `_LANGUAGE_PATH_FORWARD` 映射，未映射页面回退到目标语言首页。

## 本地构建

需要 Python >= 3.10。建议用 `uv`。快速预览散文页时跳过 autodoc:

```bash
cd docs/sphinx
UNILAB_DOCS_SKIP_AUTODOC=1 uv run --no-project --with-requirements requirements.txt sphinx-build -b html -n source build/html
```

最终发布前的完整 API 文档构建由开发者在本地执行。先在仓库根目录同步 UniLab
依赖并安装 Sphinx 依赖,再用 Sphinx 多进程构建:

```bash
uv sync
uv pip install -r docs/sphinx/requirements.txt
cd docs/sphinx
uv run --no-sync sphinx-build -j auto -b html -n source build/html
```

需要本地 live preview 时:

```bash
cd docs/sphinx
UNILAB_DOCS_SKIP_AUTODOC=1 uv run --no-project --with-requirements requirements.txt sphinx-autobuild --watch ../../src source build/html -n
```

## CI / 部署

CI 工作流在 `.github/workflows/docs.yml`:

- **PR**: prose-only HTML build(plain `sphinx-build`),跳过 API reference,
  failed 阻塞 PR。plain build 下 `versions` 上下文不存在,侧栏版本切换器不渲染
- **push to main**: prose-only build 通过后,`deploy` job 执行完整构建(安装
  UniLab + autodoc)并通过 deploy key(`UNILAB_DOC_DEPLOY_KEY` secret)推送到
  [`unilabsim/UniLab-doc`](https://github.com/unilabsim/UniLab-doc) 的
  `gh-pages` 分支,GitHub Pages 自动更新站点。完整构建安装失败时降级为
  prose-only 构建并仍然部署。历史 tag 版本始终为 prose-only(autodoc 只能
  反映当前安装的代码,给旧版本生成 API 文档既会失败也不正确)
- **手动**: `workflow_dispatch` 在 `main` 上触发时走同一套构建 + 部署;
  在其他分支触发时只做 prose-only build

deploy job 用 `sphinx-multiversion source build/html` 构建,按版本目录发布:
每个白名单 ref 构建到 `build/html/<version>/`,随后在 `build/html/index.html` 写入根
redirect(`meta refresh` → `main/en/0-index.html`),再清理各版本目录下的
`.doctrees` 缓存后发布。发布步骤带 `keep_files: true`,旧版本目录和存量根目录
页面不会被覆盖删除,旧外链保持可用。

发布的版本集合:`main` 分支(`smv_branch_whitelist = ^(main)$`)+ 每条 minor
发布线的 `x.y.0` 版本(v1.0.0、v1.1.0、v1.2.0、v1.3.0、v1.4.0、v1.5.0……)。
tag 白名单由 deploy job 的 "Compute release-line tag whitelist" 步骤从 git tag
动态计算并经 `SMV_TAG_WHITELIST` 注入,新 minor 版本在下次部署时自动出现,无需改
配置。本地构建默认只构建 `main`(`smv_tag_whitelist = ^$`);要复现全量版本,
自行导出同名环境变量即可。每个版本的 `html_baseurl` 由 conf.py 的
`_versioned_html_baseurl` 按 `smv_current_version` 动态设置,sitemap 各自正确。

PR 与 push 的检查性构建明确设置 `UNILAB_DOCS_SKIP_AUTODOC=1`,不安装 UniLab
运行时依赖,也不跑 linkcheck。下面的本地发布流程保留为 CI 部署不可用时的
fallback。

### UniLab-doc 仓的 Pages 设置

发布站点托管在 [`unilabsim/UniLab-doc`](https://github.com/unilabsim/UniLab-doc)。
该仓库的 Pages 设置保持:

- **Source**: Deploy from a branch
- **Branch**: `gh-pages` / `/ (root)`

### 本地发布到 UniLab-doc

完整 API 文档在本地构建完成后,把 `docs/sphinx/build/html/` 的内容同步到
`unilabsim/UniLab-doc` 的 `gh-pages` 分支根目录。构建方式与 CI 一致,用
sphinx-multiversion(需要本地有对应 git ref;`main` 分支存在即可,shallow clone
也能构建),构建后补写根 redirect 并清理 `.doctrees`:

```bash
# 在 UniLab 仓库根目录
uv sync
uv pip install -r docs/sphinx/requirements.txt
cd docs/sphinx
uv run --no-sync sphinx-multiversion source build/html
echo '<meta http-equiv="refresh" content="0; url=main/en/0-index.html">' > build/html/index.html
find build/html -type d -name .doctrees -exec rm -rf {} +
cd ../..
```

准备发布仓库。第一次发布时克隆:

```bash
git clone -b gh-pages git@github.com:unilabsim/UniLab-doc.git ../UniLab-doc
```

如果本地已经有 `../UniLab-doc`,先更新到最新:

```bash
git -C ../UniLab-doc checkout gh-pages
git -C ../UniLab-doc pull --ff-only
```

同步构建产物并推送。**不要加 `--delete`**:CI 发布用 `keep_files: true` 保留旧版本
目录和存量根目录页面,本地手动发布也要保留它们:

```bash
rsync -a --exclude .git docs/sphinx/build/html/ ../UniLab-doc/
touch ../UniLab-doc/.nojekyll

SOURCE_SHA=$(git rev-parse --short HEAD)
cd ../UniLab-doc
git status --short
git add -A
git commit -m "docs: publish UniLab@${SOURCE_SHA}"
git push origin gh-pages
```

`.nojekyll` 必须保留,否则 GitHub Pages 可能无法正确服务 Sphinx 的 `_static/`
等目录。推送后站点会更新到 <https://unilabsim.github.io/UniLab-doc/>。
不要把 `docs/sphinx/build/html/` 提交回 UniLab 主仓。

## 写新文档的约定

详细规则见 [`AGENTS.md`](AGENTS.md)。要点:

1. **双语平行**：英文进 `source/en/<section>/`，中文进 `source/zh_CN/<section>/`；
   同主题优先保持同路径，但不要求两棵树严格 1:1 镜像。新增英文页面如有合适的中文
   等价页，在 `conf.py` 的 `_LANGUAGE_PATH_FORWARD` 中登记映射。
2. **共享内容**：ADR、API reference、glossary、changelog、`_static` 都在根目录共享，
   不写双语；语言侧栏通过 `5-reference/` 下的 wrapper 页面链接共享资源，不把共享
   页面直接加入语言 toctree。
3. **跨语言引用**：跨语言时用绝对路径 `/<lang>/<section>/<page>`，如
   `{doc}`/zh_CN/4-developer_guide/0-index``。
4. **API 文档 = autodoc**：`api_reference/` 下页面使用 `automodule` / `autoclass` /
   `autosummary` 等指令；公共 API 的详细散文写在源码 docstring 中。
5. **图片放 `_static/`**：Sphinx 下用 `_static/assets/foo.png` 这种路径。
6. **ADR 命名**：`ADR-NNNN-kebab-title.md`，加入 `adr/ADR-0000-index.md` 索引；
   中英文 `5-reference/4-adr.md` wrapper 只链接共享索引。

页面覆盖状态以各语言索引为准。
