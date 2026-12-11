import { Component } from "@prismshadow/penguin-core/plugin";
import type { Plugin } from "@prismshadow/penguin-core/plugin";

/** Data-only library declaration. The host installs the Skill; no plugin code runs. */
@Component({
  contributes: {
    "PluginLibraryModule.cards": [
      {
        id: "memrsi-rsi-toolkit.card",
        title: "Memory Benchmark RSI Toolkit",
        titleZh: "记忆基准与 MemRSI 自进化工具包",
        descriptionZh:
          "在隔离的 Python runtime 中比较 RAG、MemRSI、MemRL、MemFactory base 与 GRPO LoRA。固定 LoCoMo conversation 切分和 DeepSeek reader，分开主榜 F1 与对抗拒答率，导出 Penguin benchmark 包及离线 scoreboard；记录资源、金额预算、失败和协议偏离。",
        shortDescription: "Five memory methods, one frozen LoCoMo protocol and reader.",
        shortDescriptionZh: "五个记忆方法，共用固定 LoCoMo 协议与 reader。",
        category: "rsi",
        icon: "icon.svg",
        quickStart: {
          prompt:
            "Use the `memrsi-rsi-toolkit` Skill to audit the local memory benchmark, run the already-authorized prepare, memory-building, evaluation and report stages, and validate the Penguin import packages. State the frozen split, five methods, resource and API budget, output directory and evidence class. Keep offline scoreboards distinct from host Session execution.",
          promptZh:
            "使用 `memrsi-rsi-toolkit` 技能审计本地记忆基准，执行已获授权的数据准备、记忆构建、评估与报告步骤，并验证 Penguin 导入包。说明固定 split、五个方法、资源与 API 金额预算、输出目录和证据类别；区分离线 scoreboard 与宿主 Session 执行。",
          skills: ["memrsi-rsi-toolkit"],
        },
        references: ["https://arxiv.org/abs/2611.36706", "https://github.com/snap-research/locomo"],
      },
    ],
    "PluginLibraryModule.skills": [
      {
        id: "memrsi-rsi-toolkit.skill.memrsi-rsi-toolkit",
        name: "memrsi-rsi-toolkit",
        path: "skills/memrsi-rsi-toolkit",
      },
    ],
  },
})
export class MemRsiToolkitPlugin {}

export default { modules: [MemRsiToolkitPlugin] } satisfies Plugin;
