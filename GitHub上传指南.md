# GitHub 上传代码库指南

## 前置准备

- [ ] 开启 VPN **全局模式**（代理端口确认：`127.0.0.1:10808`）
- [ ] 已在 GitHub 创建空仓库（**不要**勾选 README / .gitignore / License）
- [ ] 项目已写好 `.gitignore`，排除 `*.pth`、`venv/`、`.idea/` 等

---

## 一、GitHub 创建空仓库

1. 打开 https://github.com/new
2. 填写：

| 字段 | 内容 |
|------|------|
| Repository name | `你的仓库名` |
| Description | 随意 |
| Public / Private | 自选 |

3. ⚠️ **取消勾选** "Add a README file"、".gitignore"、"Choose a license"
4. 点击 **Create repository**
5. 复制仓库地址：`https://github.com/Gongkaile/你的仓库名`

---

## 二、.gitignore 模板

```gitignore
# Python
*.pyc
__pycache__/
*.pth
venv/

# IDE
.idea/
.vscode/

# 数据与实验输出
dataset/
dataset-wave/
exp/
checkpoints/

# 其他
*.tif
*.tiff
*.jpg
```

---

## 三、终端执行命令

> **注意：只需修改两处** → `你的项目路径` 和 `你的仓库名`

### 分步执行

```bash
# 1. 进入项目目录
cd "D:\你的项目路径"

# 2. 初始化 Git
git init

# 3. 配置用户信息（仅首次需要）
git config user.name "Gongkaile"
git config user.email "2084927130@qq.com"

# 4. 配置代理
git config http.proxy http://127.0.0.1:10808
git config https.proxy http://127.0.0.1:10808

# 5. 暂存所有文件
git add -A

# 6. 提交
git commit -m "Initial commit"

# 7. 添加远程仓库
git remote add origin https://github.com/Gongkaile/你的仓库名

# 8. 推送到 GitHub（master → main）
git push -u origin master:main
```

### 一键复制版（推荐）

```bash
cd "D:\你的项目路径" && \
git init && \
git config user.name "Gongkaile" && \
git config user.email "2084927130@qq.com" && \
git config http.proxy http://127.0.0.1:10808 && \
git config https.proxy http://127.0.0.1:10808 && \
git add -A && \
git commit -m "Initial commit" && \
git remote add origin https://github.com/Gongkaile/你的仓库名 && \
git push -u origin master:main
```

**只需替换两个占位符：**

| 占位符 | 替换为 |
|--------|--------|
| `D:\你的项目路径` | 项目实际路径，如 `D:\code\my-project` |
| `你的仓库名` | GitHub 仓库名，如 `my-project` |

---

## 四、验证

打开浏览器访问：

```
https://github.com/Gongkaile/你的仓库名
```

看到代码文件即表示上传成功。

---

## 五、后续更新

后续修改代码后，只需三步：

```bash
git add -A
git commit -m "更新说明"
git push
```

---

## 六、常见问题

| 问题 | 解决 |
|------|------|
| `Could not resolve host: github.com` | VPN 没开全局模式，或代理端口不对 |
| `rejected: master -> main` | 远程 main 有冲突 → 替换 `git push` 为 `git push -f origin master:main` |
| `Author identity unknown` | 执行第 3 步配置 user.name 和 user.email |
| 大文件超过 100MB 被拒 | 加入 `.gitignore` 或使用 Git LFS |
