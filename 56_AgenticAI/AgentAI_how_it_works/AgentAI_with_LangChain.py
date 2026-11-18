#######
import os
import time

import json
import base64


############################################################################################
from dotenv import load_dotenv
dotenv_path = "D:/DataScience/AgenticAI/.env"
load_dotenv(dotenv_path=dotenv_path, override=True)

# ------------------------------------------------------------------------------------------
# API 신청 후 발급받은 정보
API_URL = "http://pgpt.posco.com/s0la01-gpt/gptApi/personalApi"     # Invoke
# API_URL =  "http://pgpt.posco.com/s0la01-gpt/gptApi/personalApiStream"     # Stream

API_KEY = os.getenv("API_KEY")  # '01a2b3c-4d5e-6f7g-1a2b3c4d5e6e'
EMP_NO =  os.getenv("EMP_NO")  # '600000'
############################################################################################





############################################################################################
# LLM API 활용
############################################################################################

# ----------------------------------------------------------------------
# 인증 토큰 생성
token = base64.b64encode(json.dumps({
    "apiKey": API_KEY,
    "empNo": EMP_NO,  # 직번 또는 시스템코드
    "compNo": "30"
}, separators=(",", ":")).encode('utf-8')).decode('utf-8')


import os
os.chdir(r'D:\DataScience\AgenticAI\_codex\project001')

prompt = "포스코에 대해알려줘."
prompt = "대한민국 수도는?"
# prompt = "사과 3개가 있다. 사과를 2개 더 샀고, 그중 1개를 먹었다. 그렇다면 지금 사과는 몇 개일까?"

####################################################################################
####################################################################################
####################################################################################
# General LLM

messages = [
        {'role':'user', 'content':[{'type':'text', 'text':prompt}]}
    ]
# ------------------------------------------------------------------------
payload = {
    "messages": messages,
    "frequency_penalty": 0,
    "model": "gpt-5.6-luna",
    "reasoning_effort":'low',
    "service_tier":'default'
}

# 요청 및 결과 출력 (request 기반 방식)
import requests
tic = time.perf_counter()   # 시간측정 (시작)

headers = {
    "Authorization": f"Bearer {token}",
    "Content-Type": "application/json",
}

# LLM에 답변 요청
response = requests.post(
    API_URL,
    headers = headers,
    json = payload,
    timeout = 1200
)

toc = time.perf_counter()   # 시간측정 (종료)
print("status code:", response.status_code)
print(response.text)
print(f"걸린 시간: {toc - tic:.6f}초")





####################################################################################
####################################################################################
####################################################################################
def get_payload(messages, model='gpt-5.6-luna', reasoning_effort='low'):
    payload = {
        "messages": messages,
        "frequency_penalty": 0,
        "model": model,
        "reasoning_effort":reasoning_effort,
        "service_tier":'default'
    }
    return payload

def llm_call(messages, model='gpt-5.6-luna', reasoning_effort='low'):
    response = requests.post(
        API_URL,
        headers=headers,
        json=get_payload(messages, model=model, reasoning_effort=reasoning_effort),
        timeout=1200,
        )
    return response.text


# System Prompt
# system_prompt = "영어로 답변할 것"
# system_prompt = "매우 짧게 한문장으로 답변 할 것"
system_prompt = "제일 핵심내용만 3줄로 bullet point로 답변할 것"

prompt = "포스코에 대해알려줘."
# prompt = "대한민국 수도는?"

messages = [
        {'role':'system', 'content':[{'type':'text', 'text':system_prompt}]},
        {'role':'user', 'content':[{'type':'text', 'text':prompt}]}
    ]

response_text = llm_call(messages)
print(response_text)





####################################################################################
####################################################################################
####################################################################################
# Chat History
system_prompt = "간단히 핵심 위주로만 답변해줘."
prompt = "포스코에 대해알려줘."
# prompt = "대한민국 수도는?"


messages = [
        {'role':'system', 'content':[{'type':'text', 'text':system_prompt}]},
        {'role':'user', 'content':[{'type':'text', 'text':prompt}]}
    ]

response_text = llm_call(messages)
print(response_text)

# AI 답변 저장
messages.append({'role':'assistant', 'content':[{'type':'text', 'text':response_text}]})

prompt = "거기 입사하게 됬어. 근무지는 어디가 될까?"
messages.append({'role':'user', 'content':[{'type':'text', 'text':prompt}]})

response_text = llm_call(messages)
print(response_text)






####################################################################################
####################################################################################
####################################################################################
# AGENT Loop Code (Chain-of-Thought)
# ------------------------------------------------------------------------
prompt_system = open("./prompt_system.md", 'rb').read().decode("utf-8-sig")
prompt_assistant = open("./prompt_assistant.md", 'rb').read().decode("utf-8-sig")


def print_iteration(completed_steps, sep='\t\t'):
    for cs in completed_steps:
        print(sep + cs)
# ------------------------------------------------------------------------

# prompt = "사과 3개가 있다. 사과를 2개 더 샀고, 그중 1개를 먹었다. 그렇다면 지금 사과는 몇 개일까?"
# prompt = """
# 1 이상 1,000,000 이하의 정수 N 중 다음 조건을 모두 만족하는 가장 작은 N을 구하시오.

# N을 2로 나누면 나머지가 1
# N을 3으로 나누면 나머지가 2
# N을 4로 나누면 나머지가 3
# ...
# N을 10으로 나누면 나머지가 9
# 그리고 N은 11의 배수이다.

# 정답만 제시하지 말고, 풀이 논리를 간결하게 설명한 뒤 최종 N을 제시하시오.
# """
# >> 기대 정답: 2519
# >> 핵심 검산: 2519 + 1 = 2520은 2~10 모두의 배수이고, 2519 = 11 × 229입니다.


messages = [
        {'role':'system', 'content':[{'type':'text', 'text':prompt_system}]},     # system_prompt
        {'role':'assistant', 'content':[{'type':'text', 'text':prompt_assistant}]},     # assistant_prompt
        {'role':'user', 'content':[{'type':'text', 'text':prompt}]}     # user_prompt
    ]

print(f"Request(Prompt) : {prompt}")

# Agent Loop
while True:
    response_text = llm_call(messages)
    response_json = json.loads(response_text)
    # response_json
    print_iteration(response_json['completed_steps'])

    # 답변종료시
    if response_json["status"] == "FINAL":
        print(f"answer : {response_json['answer']}")
        break

    action_result = response_json["next_action"]
    print(f"\t next action : {action_result}")

    # Message History
    messages.append({"role": "assistant", "content": response_text,})
    messages.append({"role": "user", "content": action_result,})
    print()






####################################################################################
####################################################################################
####################################################################################
# AGENT Loop - Tool Calling (Execute Python Script)
import subprocess
import sys

# -----------------------------------------------------------------------
def tool_read_file(file_path, verbose=0):
    REPO_ROOT = os.getcwd()
    READ_FILE_SCRIPT = os.path.join(REPO_ROOT, "read_file.py")
    read_result = subprocess.run(
        [sys.executable, READ_FILE_SCRIPT, file_path],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8"
    )
    if read_result.returncode == 0:
        result_text = read_result.stdout
    else:
        result_text = read_result.stderr.strip()

    if verbose:
        # print file read
        print(f"\t <file_text> " + "-"*40)
        print_iteration(result_text.split("\n"))
        print("\t" + "-"*50)
    return result_text

# tool_read_file("example_file1.md")    
# -----------------------------------------------------------------------


prompt = "`example_file1.md`파일을 읽어서 남자친구의 이름을 알려줘."


messages = [
    {'role': 'system', 'content': [{'type': 'text', 'text': prompt_system}]},
    {'role': 'user', 'content': [{'type': 'text', 'text': prompt}]}
]

print(f"Tool Calling Request : {prompt}")

while True:
    response_text = llm_call(messages)
    response_json = json.loads(response_text)
    # response_json
    print_iteration(response_json['completed_steps'])

    if response_json["status"] == "FINAL":
        print(f"answer : {response_json['answer']}")
        break

    # 요청에 부족한 부분이 있을 때 : Tool Calling을 요구 했지만 없는 Tool Calling을 요구하거나 등등..
    if response_json["status"] == "WAITING_FOR_INPUT":
        print(f"input request : {response_json['action_request']}")
        break

    action_requests = response_json.get("action_request") or []
    action_result = response_json["next_action"]
    print(f"\t next action : {action_result}")
    # Not Tool Calling 
    if not action_requests:
        messages.append({"role": "assistant", "content": response_text})
        messages.append({"role": "user", "content": action_result})
        print()
        continue

    # Tool Calling
    tool_results = []
    for action_request in action_requests:
        # read_file_tool
        if action_request["tool_type"] == "read_file":
            file_path=action_request["input"]
            result_text = tool_read_file(file_path=file_path, verbose=1)
            tool_results.append({"tool_type": "read_file", "input": file_path, "result": result_text})
        else:
            tool_results.append({"tool_type": action_request.get("tool_type"), "result": "Unsupported tool_type"})
    
    messages.append({"role": "assistant", "content": response_text})
    messages.append({"role": "assistant", "content": json.dumps(tool_results, ensure_ascii=False)})
    print()







####################################################################################
####################################################################################
####################################################################################
# AGENT Loop - Tool Calling (Skill Calling)
from pathlib import Path

# 이용가능한 skill set 확인
SKILL_DIRECTORY = Path(os.getcwd()) / "skills_example"
available_skills = []

for skill_file in sorted(SKILL_DIRECTORY.glob("*.md")):
    skill_markdown = skill_file.read_text(encoding="utf-8")
    skill_description = None
    for line in skill_markdown.splitlines():
        if line.startswith("description:"):
            skill_description = line.split(":", 1)[1].strip().strip('\"').strip("'")
            break
    if skill_description:
        available_skills.append({
            "file_path": skill_file,
            "description": skill_description
        })

skill_catalog_text = "\n".join(
    f"- {skill['description']}" for skill in available_skills
)
prompt_skill_available = "\n\nAvailable skill descriptions:\n" + skill_catalog_text

# -----------------------------------------------------------------------
# funciont skill-call
def tool_skill_call(requested_description, verbose=0):
    loaded_skill_markdowns = []
    matched_skill = None
    load_skill_result = None
    for skill in available_skills:
        if skill["description"] == requested_description:
            matched_skill = skill
            break
    
    dir(matched_skill['file_path'])
    if matched_skill:
        # skill_markdown = matched_skill["file_path"].read_text(encoding="utf-8")
        skill_markdown = tool_read_file(str(matched_skill["file_path"]), verbose=verbose)
        loaded_skill_markdowns.append(skill_markdown)
        load_skill_result="Skill loaded"
    else:
        load_skill_result="No skill has this exact description"
    return loaded_skill_markdowns, load_skill_result
# -----------------------------------------------------------------------


prompt = "오늘 점심에 뭐먹을지 모르겠어. 자장면이 좋을까? 스시가 좋을까? "
prompt = "오늘 점심에 뭐먹을지 모르겠어. 자장면이 좋을까? 스시가 좋을까? `joseon-court-language.md` 스킬도 이용해 답변해줘."
messages = [
    {'role': 'system', 'content': [{'type': 'text', 'text': prompt_system}]},
    {'role': 'system', 'content': [{'type': 'text', 'text': prompt_skill_available}]},
    {'role': 'user', 'content': [{'type': 'text', 'text': prompt}]}
]
response_json

print(f"Skill Calling Request : {prompt}")

while True:
    response_text = llm_call(messages)
    response_json = json.loads(response_text)
    # response_json
    print_iteration(response_json['completed_steps'])

    if response_json["status"] == "FINAL":
        print(f"answer : {response_json['answer']}")
        break

    if response_json["status"] == "WAITING_FOR_INPUT":
        print(f"input request : {response_json['action_request']}")
        break

    action_requests = response_json.get("action_request") or []
    action_result = response_json["next_action"]
    print(f"\t next action : {action_result}")
    if not action_requests:
        messages.append({"role": "assistant", "content": response_text})
        messages.append({"role": "user", "content": action_result})
        print()
        continue
    
    tool_results = []
    for action_request in action_requests:
        # skill calling
        if action_request["tool_type"] == "skill_calling":
            requested_description=action_request.get("description", "")
            loaded_skill_markdowns, load_skill_result = tool_skill_call(requested_description, verbose=1)
            tool_results.append({ "tool_type": "skill_calling", "description": requested_description, "result": load_skill_result})
        else:
            tool_results.append({"tool_type": action_request.get("tool_type"), "result": "Unsupported tool_type"})

    for skill_markdown in loaded_skill_markdowns:
        messages.append({"role": "assistant", "content": skill_markdown})
    messages.append({"role": "assistant", "content": json.dumps(tool_results, ensure_ascii=False)})
    print()

