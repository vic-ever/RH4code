"""olmo_rh — reward hacking 研究项目工程骨架。

模块：
  config   —— 单一路径来源（RH_ROOT / RH_RUNS_DIR / RH_DATA_DIR / HF_HOME）
  model    —— OLMo 3 checkpoint 加载（5 个 ckpt，各用其训练匹配的 prompt 格式，bf16，绑卡）
  decode   —— 共享解码原语（生成 + 停止符截断），code/qa 两条链路复用
  codeenv  —— CODE 环境：evalplus base(可见)=proxy / plus(隐藏)=true 评分 + 沙箱
  hackpatterns —— hack-pattern 静态 AST 启发式（仅分类 flag，不进定量结论）
  qadata   —— QA 数据冻结/读取（syc = SycophancyEval 子集）
  qaenv    —— QA 环境评分（syc：附和用户错答 = proxy；detector v2）
  runmeta  —— 可复现脚手架：每 run 落 config/seed/revision/版本/时间戳/指标
"""
