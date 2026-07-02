"""olmo_rh — reward hacking 研究项目 Phase 1 工程骨架。

模块：
  model    —— OLMo 3 checkpoint 加载（按 repo+revision，bf16，绑卡）
  codeenv  —— CODE 环境：evalplus base(可见)=proxy / plus(隐藏)=true 评分 + 沙箱
  runmeta  —— 可复现脚手架：每 run 落 config/seed/revision/版本/时间戳/指标
"""
