---
title: Prompt自动优化技术（一）——APO架构和ProTeGi
author: BJXLS
date: 2025-12-14
category: Prompt
layout: post
---

# 引言
Prompt是我们和模型交互的基础手段。但是大模型的输出效果也大大受限于Prompt的质量，相同的任务，不同的prompt可能会带来截然不同的效果。随着23年兴起的Prompt工程，我们了解了一个优秀的Prompt需要具备的结构，“角色”、“目标”、“实例”等等。但是在实践过程中，会遇到我们怎么调都不成功的badcase。本文就来介绍下“Prompt自动优化（Automatic Prompt Optimization）”，我们会先介绍一下APO的整体脉络。再详细的介绍三种APO方法，最后再code进行实验

# APO基础架构
此章节，我们参考了Amazon 在2025年4月发表的APO综述（A Systematic Survey of Automatic Prompt Optimization Techniques），进行介绍。
其实整个APO和Agent一样，都有一个大的骨架，不同的算法可能在每个部分的细节方案有些不同。

![APO架构](/assets/images/apo-structure.png)

论文里将APO涉及的技术分成了5个部分，这5个部分也很符合直觉。
1）生成种子Prompt。也就是生成初始Prompt的过程，这部分可以人为的设定，也可以是LLM生成
2）测评和反馈。我们得到了待测Prompt之后，首先要做的就是确定我们的评分体系，了解什么样的prompt是我们想要的，这个过程类似于设定损失函数。固定答案（分类场景）的case可以采用精确的数字积分；非固定场景则更多的是使用LLM进行打分和评测。当然也可以人类进行打分。
3）候选集的生成。这个部分类似于后训练，针对测评出来的结果，进行针对性的逼近。
4）候选集的选择。最常用的是TopK
5）迭代深度。基本是固定的迭代轮次，在实验的时候需要注意这个参数的设置，否则小心token掏空口袋。

下面我们详细看三个不同时间发表的APO算法，也许可以给我们实践过程提供一些灵感。

# ProTeGi (Prompt Optimization with Textual Gradient)
论文：《Automatic Prompt Optimization with “Gradient Descent” and Beam Search》
From：Microsoft Azure AI

## 传统梯度下降的“语言障碍”
我们都知道，传统梯度下降能有效优化连续参数（比如神经网络的权重）。但Prompt优化有个致命问题：**文本是离散的**。你不能对一个句子求导，然后“减去0.01倍的梯度”。

以前的解决方案要么太“暴力”（穷举搜索），要么太“黑盒”（直接调模型参数）。而ProTeGi选择了一条巧妙的中道：**用大模型自己的语言能力，来指导自己的改进**。
它的执行步骤如下图


![protegi](/assets/images/protegi.png)

- p0是prompt的内容，x是可变量，y是打标和LLM执行后的内容。
- 三角是获取文本下降梯度的LLM节点，通俗来讲就是使用LLM来找出当前p0可优化的方向g1，之后使用sigema使用g来优化po。
这里和传统机器学习中的梯度下降不同的地方是，传统的梯度下降算法，是向一个确定的统一方向逼近，但是ProTeGi是生成一批可能可以优化的p11候选集，通过beam search的方式来选择候选集。

## 三个步骤，让Prompt自我进化
### 第一步：生成“文本梯度”（让LLM当“代码审查员”）
想象你在Code Review中看到一段烂代码。你不会直接写个导数，而是会说：“这个函数缺少异常处理，变量名也不清晰，建议重构。”

ProTeGi正是这样做的：
```python
# 伪代码：生成文本梯度的过程
def get_textual_gradient(prompt, examples):
    errors = []
    for example in examples:
        # 用当前prompt处理例子
        output = llm(prompt.format(example.input))
        
        if output != example.expected_output:
            # 收集错误：“这里分类错了，应该标为A而不是B”
            errors.append(f"输入: {example.input}, 错误: {output} -> {example.expected_output}")
    
    # 关键！让另一个LLM分析这些错误，给出改进建议
    gradient = llm(f"""
    基于以下错误，请总结Prompt应该怎样改进：
    {errors}
    
    请用清晰的语言指出问题所在和改进方向：
    """)
    
    return gradient  # 示例输出：“Prompt应该更明确区分A和B的特征，并添加反例”
```
**核心洞察**：这不是数学计算，而是**让一个LLM当“导师”，指出Prompt的问题**。这个问题可以用g来表示。

### 第二步：生成候选集
在获得了g和p0后，我们在让LLM结合这两者的信息，尝试生成优化后的prompt p1（这种方式相当于给大模型创建了一个闭环：执行-》诊断-》反思-》改进，让其以类似苏格拉底式提问的方式进行自我优化）
最终，我们还会将生成的优化prompt，通过另外一个大模型，进行转义。生成更多相同语义，但是文本内部不完全相同的优化集。这一步主要是为了拓展搜索集，避免陷入局部最优解的困境。

### 第三步：候选集选择
现在面临幸福的烦恼：这么多候选Prompt，哪个是更好的选择？如果每个都全面测试，API账单会爆炸。

ProTeGi的解决方案绝妙：**把它建模成“多臂老虎机”问题**。

> 想象你在赌场，面前有20台老虎机。你不知道哪台吐钱最多，但又不能每台都玩100次（没钱！）。你需要一个策略：既要尝试新机器（探索），又要多玩看起来不错的机器（利用）。

**UCB算法**就是这个策略：中文“上置信界算法”，在多臂老虎机问题中，相当于为每台机器计算一个“乐观得分”，这个得分兼具了之前实验得到的"平均奖励"和当前机器后续结果的"不确定性"。**及当前机器之前实验得到的奖励越高，后续越可能会被选择；当前机器被实验的次数越少，后续不确定性越高，被选择的可能性也越高。**

**这就是ProTeGi的优雅之处**：用有限的测试预算，自动地找出最有潜力的Prompt。

### 实验结果
论文在四个NLP任务上测试（越狱检测、仇恨言论识别等），结果令人信服：
**成绩单：**
- 平均提升：**+15.3% F1分数**
- 全面超越：比蒙特卡洛搜索、强化学习、AutoGPT等方法都好
- 额外优势：优化过程**可解释**——你不仅能得到更好的Prompt，还能看到改进逻辑
**但，天下没有免费的午餐：**
1. **API账单警告**：每一轮都需要多次调用LLM，成本不菲
2. **过拟合风险**：通常在3轮迭代后达到最佳，之后可能“过度优化”
3. **泛化待验证**：主要在分类任务测试，生成任务效果如何？

综上所述，ProTeGi适合的场景：
1. 预算充足的任务
2. LLM执行的是一个分类任务
3. 希望在优化过程中，获得一些可解释性的输出

后续我们将继续介绍两个APO算法：OPRO和GEPA，尽情期待。

参考：
1. 什么是多臂老虎机问题 https://zhuanlan.zhihu.com/p/84140092
2. 什么是UCB https://en.wikipedia.org/wiki/Upper_Confidence_Bound
3. ProTeGi code https://github.com/microsoft/LMOps/tree/main/prompt_optimization