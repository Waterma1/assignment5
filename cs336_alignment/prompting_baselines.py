import os,json
from cs336_alignment.vllm_utils import VLLMServer
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn,question_only_reward_fn

def read_batch_jsonl(file_path,prompt_path,batch_size):
    # 读取提示词模板
    with open(prompt_path,"r",encoding="utf-8") as f:
        prompt_template=f.read()

    # 批量存储问题与答案
    batch_questions=[]
    batch_answers=[]
    with open(file_path,"r",encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if not line:
                continue
            # 将问题导入模板并保存正确答案
            record=json.loads(line)
            # 用format替换答案
            input_text=prompt_template.format(question=record["question"])  
            ground_truth=record["answer"].split("####")[-1].strip()
            batch_questions.append(input_text)
            batch_answers.append(ground_truth)
            
            if len(batch_questions)==batch_size:
                yield batch_questions,batch_answers
                batch_questions=[]
                batch_answers=[]

        if batch_questions:
            yield batch_questions,batch_answers

def count_reward_categories(rewards,categories):
    # 判断奖励类型
    if rewards=={
        "format_reward": 1.0,
        "answer_reward": 1.0,
        "reward": 1.0
    }:
        categories["format_reward 1 and correct_reward 1"]+=1
    elif rewards=={
        "format_reward": 1.0,
        "answer_reward": 0.0,
        "reward": 0.0
    }:
        categories["format_reward 1 and correct_reward 0"]+=1
    elif rewards=={
        "format_reward": 0.0,
        "answer_reward": 0.0,
        "reward": 0.0
    }:
        categories["format_reward 1 and correct_reward 0"]+=1

batch_size=5
file_path='./data/gsm8k/test.jsonl'
question_only_prompt="./cs336_alignment/prompts/question_only.prompt"
zero_shot_prompt="./cs336_alignment/prompts/r1_zero.prompt"
few_shot_prompt="./cs336_alignment/prompts/r1_zero_three_shot_gsm8k.prompt"

question_only_output_path="./result/prompting_baselines/question_only.jsonl"
zero_shot_output_path="./result/prompting_baselines/zero_shot.jsonl"
few_shot_output_path="./result/prompting_baselines/few_shot.jsonl"

sampling_params={"temperature":1.0,"max_tokens":512,"n":1,"seed":0}

# 该类可以调取函数辅助处理
model=VLLMServer(model_id="allenai/OLMo-2-0425-1B",gpu=0)

if __name__=="__main__":
    model.start()
    # 1.只有问题
    with open(question_only_output_path,"w",encoding="utf-8") as f:
        categories={"format_reward 1 and correct_reward 1":0,"format_reward 1 and correct reward 0":0,"format_reward 0 and correct reward 0":0}
        for idx,(questions,answers) in enumerate(read_batch_jsonl(file_path,question_only_prompt,batch_size)):
            # vLLM代理回答
            responses=model.generate_completions(
                questions,
                sampling_params,
                batch_size=1
            )
            # 对模型输出的答案进行判别
            for index,response in enumerate(responses):
                result={}
                rewards=question_only_reward_fn(response.text,answers[index])

                count_reward_categories(rewards,categories)

                # 将结果写入jsonl文件
                result={"id":idx*batch_size+index,"prompt":questions[index],"ground_truth":answers[index],"response":response.text,"rewards":rewards}
                line=json.dumps(result)
                f.write(line+"\n")

        line=json.dumps(categories)
        f.write(line+"\n")

    sampling_params['stop'] = ["</answer>"]
    sampling_params['include_stop_str_in_output'] = True
    
    # 2.零样本思考
    with open(zero_shot_output_path,"w",encoding="utf-8") as f:
        categories={"format_reward 1 and correct_reward 1":0,"format_reward 1 and correct reward 0":0,"format_reward 0 and correct reward 0":0}
        for idx,(questions,answers) in enumerate(read_batch_jsonl(file_path,zero_shot_prompt,batch_size)):
            # vLLM代理回答
            responses=model.generate_completions(
                questions,
                sampling_params,
                batch_size=1
            )
            # 对模型输出的答案进行判别
            for index,response in enumerate(responses):
                result={}
                rewards=r1_zero_reward_fn(response.text,answers[index])

                count_reward_categories(rewards,categories)

                result={"id":idx*batch_size+index,"prompt":questions[index],"ground_truth":answers[index],"response":response.text,"rewards":rewards}
                line=json.dumps(result)
                f.write(line+"\n")

        line=json.dumps(categories)
        f.write(line+"\n")

    # 3.少样本思考
    with open(few_shot_output_path,"w",encoding="utf-8") as f:
        categories={"format_reward 1 and correct_reward 1":0,"format_reward 1 and correct reward 0":0,"format_reward 0 and correct reward 0":0}
        for idx,(questions,answers) in enumerate(read_batch_jsonl(file_path,few_shot_prompt,batch_size)):
            # vLLM代理回答
            responses=model.generate_completions(
                questions,
                sampling_params,
                batch_size=1
            )
            # 对模型输出的答案进行判别
            for index,response in enumerate(responses):
                result={}
                rewards=r1_zero_reward_fn(response.text,answers[index])

                count_reward_categories(rewards,categories)

                result={"id":idx*batch_size+index,"prompt":questions[index],"ground_truth":answers[index],"response":response.text,"rewards":rewards}
                line=json.dumps(result)
                f.write(line+"\n")

        line=json.dumps(categories)
        f.write(line+"\n")

    model.stop()

