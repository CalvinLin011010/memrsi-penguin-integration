# TODO

绿色是本周立刻开始做的，**先做起来，过程中发现新问题**

https://x\.com/Xudong07452910/status/2130097891440021797

# TabSkill\-Bench \+ RSI 继续延伸

总目标：表格领域 skill bench  \+ RSI

[RSI梳理](https://my.feishu.cn/wiki/Pg4UwTgazixRxpk9B8jchjKznVe?create_from=create_doc_to_wiki)

## 12\.09：

### **TODO：**

1. 熟悉文献：熟悉 SkillTab\-Bench 的仓库代码（@刘壮 找志腾要），熟悉 EvoCoWork、RSI bench（重点总结RSI数据集区别于其他数据集的特点，测评什么，skill 相关的属性等） **@刘壮**

2. 列出 基于SkillTab\-Bench 的仓库代码 需要做 RSI 改造的点，测评的方法，形成初步改造方案并开始改造（聚焦 skill） **@刘壮**

3. 表格领域的skill 自进化测评

## 参考内容：

[RSI梳理](https://my.feishu.cn/wiki/Pg4UwTgazixRxpk9B8jchjKznVe?create_from=create_doc_to_wiki)

EvoCoWork：https://arxiv\.org/pdf/2610\.14828

RSIbench： https://x\.com/ScaleAILabs/status/2128216058708492468

[COLING\_SkillTab\_Bench\-8\.pdf](图片和附件/COLING_SkillTab_Bench-8.pdf)



# RSI 方法：

## 1209：

### **TODO：**

1. 调研梳理现在RSI 方法，尤其是 penguin harness 上的已复现的方法，总结归纳 （比如进化什么，怎么测评）

    **为了后续的 RSI方法创新。@林润 @志腾**

    https://github\.com/Prism\-Shadow/penguin\-harness

2. 基于调研内容，丰富AwesomeRSI的论文清单 @志腾

https://club\.penguin\.ooo/zh/quests/

![image\.png](图片和附件/image.png)

3. MemRSI 看下，提交plugin任务，合并到 penguin 仓库 @林润

![image\.png](图片和附件/image%201.png)

4. 调研 Model Abstention方法，以及和 RSI 结合的范式，梳理总结。并找到 1\-2 篇影响力大的RSI相关工作作为 baseline，准备复现 @林润

5. Penguin harness 论文：有需要跑的相关实验/论文润色，可以跑一些（**飞书链接**）

https://x\.com/Xudong07452910/status/2130097891440021797



# Autobench

通过autoresearch 的方式做 bench

## 1209

### TODO：

1. 梳理 autobench，以及类似 vibe data 相关工作，下次分享一下 @新程 @书铭

autobench：https://facebookresearch\.github\.io/RAM/blogs/autobench/

https://arxiv\.org/abs/2610\.38882

2. 复现 autobench 的方法，先在**某个领域（表格，或之前调研的领域）**上尝试，能否构建高质量的bench。**发现 autobench 的问题（过于简单、同质、区分度不高），注意和 RSI 结合。**

3. 用类比vibe coding 的方式去 vibe data。类比 vibe coding，思考 vibe data 仍面临的挑战

vibe data：https://x\.com/FanqingMengAI/status/2130298824740810922

4. 提一些社区 PR（某领域调研）

调研的领域 benchmark文献：https://github\.com/Prism\-Shadow/AutoBench\-Knowledge\-Base/tree/main/Material\-Collection

5. 贡献 tableQA benchmark，evaluation（暂定 spreadsheet v2/ officeQA bench，并测评方法的通用框架的效果）。**找当前方法在表格领域 / 办公领域的挑战**

6. 思考目标：少量信息 auto产生 benchmark（为了能从通用场景快速变成专业场景）：

1 条样本/badcase能否变成一个 benchmark？

1 个业务的 pipeline/skill 能否变成一个 benmark？

1 个 XXXX能否变成一个 benmark？

4. 和数据合成结合：如果能达到以上，加上sft，就可以完成专业领域的飞轮。可以参考数据增强的方法，某种程度上的 zero shot data augment？



https://my\.feishu\.cn/wiki/Pg4UwTgazixRxpk9B8jchjKznVe?create\_from=create\_doc\_to\_wiki







### 12\.09 研发任务看板

**飞书粘贴建议**：直接复制上方表格粘贴到**飞书文档**即可自动转为原生表格；如果要导入**飞书多维表格**，建议将「方向模块」「优先级」「状态」设为单选字段，「负责人」设为人员字段。

