import torch
import time
import json
import math
import re
from collections import OrderedDict
from wordfilter import Wordfilter
import random
import textwrap

novel_id = time.time()
wordfilter = Wordfilter()

# from src.evals.lm_scoring import load_model

import torch
# from transformers import AutoModelForCausalLM, AutoTokenizer
# from accelerate import Accelerator
from transformers import pipeline
import argparse

import tiktoken
encoding = tiktoken.get_encoding('gpt2')


device = "cpu"
if torch.cuda.is_available():
    device = "cuda"
elif (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
    device = "mps"

device_type = "cuda" if device.startswith("cuda") else "cpu"


parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument("--word-count", type=int, default=5000)
parser.add_argument("--starter", type=str, default="CHAPTER ONE\n\nMizzenmast Hill's daughter, Mizzenmast Hill,")

def count_words(text:str) -> int:
    words = re.findall(r'\b\w+\b', text)
    return len(words)

roman_numerals = [
    (1000, "M"),
    (900, "CM"),
    (500, "D"),
    (400, "CD"),
    (100, "C"),
    (90, "XC"),
    (50, "L"),
    (40, "XL"),
    (10, "X"),
    (9, "IX"),
    (5, "V"),
    (4, "IV"),
    (1, "I")
]
def to_roman(num:int) -> str:
    assert(num > 0)
    roman = ''
    while num > 0:
        for i, r in roman_numerals:
            while num >= i:
                roman += r
                num -= i
    return roman

wordfilter.clearList()
with open("badwords.txt", "r") as f:
    data = f.read()
    wordfilter.addWords(data.split("\n"))


REJECT_LIST = [
    "[Illustration", 
    "CHAPTER", 
    "PART ",
    "[Footnote", 
    "_Page_", 
    "    * _", 
    "CHAP.", 
    ".,.,", 
    ".,,,.", 
    ".,.", 
    ",.", 
    ",!", 
    ",:", 
    ":,", 
    "[Sidenote", 
    "[", "]", 
    "„"]


generator = pipeline("text-generation", model="ikarth/openpd-gpt2-v1")

SHORT_INFERENCE_ARGS = dict(
    min_new_tokens = 2,
    do_sample = True,
    temperature = 1.0,
    min_p = 0.15,
    repetition_penalty = 1.36,
    no_repeat_ngram_size = 5,
)

BOOK_INFERENCE_ARGS = dict(
    min_new_tokens = 3,
    do_sample = True,
    temperature = 1.0,
    min_p = 0.16,
    repetition_penalty = 1.6
)

def generate_titles(generator, inference_args=SHORT_INFERENCE_ARGS, prompt = "LIBRARY RECORDS\nOur catalog of novels in the fiction section includes the following titles:\n1. ", prefill:list[str]=[]):
    catalog_list = []
    highmark = 0
    if prefill:
        for i, p in enumerate(prefill):
            prompt += f"{p}\n{i+2}. "
            highmark = i+2
    for i in range(4):
        print(prompt)
        catalog = generator(prompt, 
                    # stop_sequence="\n", 
                    return_full_text = False,
                    **inference_args)
        print(catalog)
        catalog_item = catalog[0]["generated_text"].partition("\n")[0].strip()
        if len(catalog_item) > 0:
            rejects = ["3.  4.  5.  6.  7.", "6.  7.", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
            if any(map(lambda x: x in catalog_item, rejects)) or wordfilter.blacklisted(catalog_item):
                pass
            else:
                prompt += catalog_item + f"\n{i+2+highmark}. "
                catalog_list += [catalog_item]
    return catalog_list

def generate_contents(generator, book_title=None, num_of_chapters=7, num_of_acts=3, inference_args=SHORT_INFERENCE_ARGS):
    accum = "\n\nCONTENTS\n"
    if isinstance(book_title, str):
        accum = f"*** START OF THE PROJECT GUTENBERG EBOOK {book_title} ***" + "" + accum
    chapter_titles = []
    chapters_per_act = 1 + math.ceil(num_of_chapters / num_of_acts)
    # for i in range(num_of_acts):
    #     accum += f"\n## ACT {to_roman(i+1)}"
    next_act_start = 999
    last_act = 0
    chap_number = 1
    for n in range(num_of_chapters):
        if n >= next_act_start:
            accum += f"\n\nACT {to_roman(last_act+1)}\n"
            last_act += 1
            next_act_start += chapters_per_act
            chapter_titles += [f"\nACT {to_roman(last_act+1)}\n"]
        keep_going = 0
        chap_title = ""
        while len(chap_title) < 2 and keep_going < 5:
            chap_num = f"CHAPTER {to_roman(chap_number)}"
            chap_title = generator(accum + f"\n  {chap_num}:", 
                stop_sequence="\n", 
                return_full_text = False,
                **inference_args)
            chap_title = chap_title[0]["generated_text"].partition("\n")[0].strip()
            keep_going += 1
        if len(chap_title) >= 2:
            accum += f"\n{chap_num}: {chap_title}"
            chapter_titles += [chap_title]
            chap_number += 1
    return accum, chapter_titles

def clean_output(text:str) -> str:
    text = re.sub(r'\n +', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'  +\n', ' \n', text)
    text = re.sub(r'([^\S\n]*\n(?:[^\S\n]*\n)+[^\S\n]*)|[^\S\n]*\n[^\S\n]*', lambda x: x.group(1) or ' ', text)
    return text   

def clean_chapter(prompt_text:str) -> str:
    prompt_text = re.sub(r'\n{3,}', '\n\n', prompt_text) 
    prompt_text = re.sub(r'([^\S\n]*\n(?:[^\S\n]*\n)+[^\S\n]*)|[^\S\n]*\n[^\S\n]*', lambda x: x.group(1) or ' ', prompt_text)
    return prompt_text

def extract_end(text:str, token_limit:int=128) -> str:
    text_paras = text.split("\n\n")
    while len(encoding.encode("\n\n".join(text_paras))) > token_limit and len(text_paras) > 0:
        text_paras = text_paras[1:]
    if len(text_paras) < 1:
        text_paras = [text[-256:]]
    out_text = "\n\n".join(text_paras)
    if len(out_text) > 1024:
        out_text = out_text[-1024:]
    return out_text

INTRO_CLAUSES = [
    "O Muse, recount to me the causes",
    "When in the course",
    "It was a bleak and rainy",
    "The sign on the door read 'Mizzenmast Hill'",
    "Dearest reader, it would shock you to know",
    "I shall never forget that night"
]

def generate_chapter(chapter_title, story_so_far:list[str], chapter_number=1, inference_args=BOOK_INFERENCE_ARGS, book_title:str="", intro_clause:str="", chapter_wc_limit:int=500, paragraph_wc_limit:int=250, debug=False, temperature_baseline=0.5, max_para_in_chapter:int=35, toc_text:str=""):
    last_chapter = ""
    if len(story_so_far) > 1:
        last_chapter = story_so_far[-1]
    chapter_start = f"CHAPTER {to_roman(chapter_number)}: {chapter_title}\n\n"
    prompt_begin = chapter_start
    print(f"[GENERATING {chapter_start}]")
    chapter_body = []
    chapter_text = ""
    if chapter_number == 1:
        if len(intro_clause) < 1:
            intro_clause = random.choice(INTRO_CLAUSES)
        chapter_body = [intro_clause]
        chapter_text = intro_clause
    
    if len(last_chapter) > 0:
        last_end = extract_end(last_chapter)
        if len(last_end) < 8:
            breakpoint()
        chapter_start = "*** START OF THE PROJECT GUTENBERG EBOOK " + book_title + " ***\n\n* * *\n\n"  + extract_end(last_chapter) + "\n\n* * *\n\n\n" + chapter_start
        prompt_begin = "*** START OF THE PROJECT GUTENBERG EBOOK " + book_title + " ***\n\n* * *\n\n"
    else:
        if chapter_number > 1:
            breakpoint()
        if len(book_title) > 1:
            chapter_start = "*** START OF THE PROJECT GUTENBERG EBOOK " + book_title + " ***\n\n" + toc_text + "\n\n* * *\n\n" + chapter_start #+ "\n\n~~ * ~~\n\n"
            prompt_begin = "*** START OF THE PROJECT GUTENBERG EBOOK " + book_title + " ***\n\n"
        else:
            breakpoint()
    # intro = generator(chapter_start + "\n\nIN WHICH--", 
    #             stop_sequence="\n", 
    #             return_full_text = False,
    #             **inference_args)
    # print(intro)
    # intro = intro[0]["generated_text"].partition("\n")[0].strip()
    chapter_wc = 0

    cur_temperature = temperature_baseline

    stats = []

    keep_going = 0
    intro = ""
    prompt_start=0
    while chapter_wc < chapter_wc_limit and keep_going < max_para_in_chapter:
        chapter_text = "".join(chapter_body)
        if debug:
            print("==========")
            print(chapter_start + chapter_text)
            print("============")
            print(chapter_body)
            print("============")
        prompt_text = chapter_start + intro + chapter_text
        prompt_text = re.sub(r'\n{3,}', '\n\n', prompt_text) 
        prompt_text = re.sub(r'([^\S\n]*\n(?:[^\S\n]*\n)+[^\S\n]*)|[^\S\n]*\n[^\S\n]*', lambda x: x.group(1) or ' ', prompt_text)
       
        prompt_text = textwrap.fill(prompt_text, break_long_words=False)
        prompt_paras = prompt_text.split("\n\n")
        prompt_text = "\n\n".join(prompt_paras[prompt_start:])
        tokens = encoding.encode(prompt_text)
        #print(f"token length {len(tokens)}")
        prompt_start = 0
        initial_prompt_text = prompt_text
        while len(tokens) > 512 and len(prompt_text) > 32:
            prompt_paras = prompt_text.split("\n\n")
            if len(prompt_paras) > 2:
                prompt_start += 1
                prompt_text = "\n\n".join(prompt_paras[prompt_start:])
                #print(f"\t\t truncate to start at paragraph {prompt_start}")
            else:
                prompt_start = 0
                if "\n" in prompt_text:
                    prompt_paras = prompt_text.split("\n")
                    prompt_text = "\n".join(prompt_paras[1:])
                    #print(f"\t\ttruncate paragraph to {len(prompt_text)}")
                else:
                    if len(prompt_text) > 256:
                        prompt_text = prompt_text[256:]
                        #print(f"\t\ttruncate line to {len(prompt_text)}")
            if len(prompt_text) < 256:
                prompt_text = initial_prompt_text[-256:]
            if len(prompt_text) < 32:
                print("Prompt length ailure")
                breakpoint()

            tokens = encoding.encode(prompt_text)
            print(f"token length {len(tokens)}")

        if prompt_text.startswith("***"):
            pass
        else:
            prompt_text = prompt_begin + prompt_text
        prompt_text = re.sub(r'\n +\Z', '\n', prompt_text)
        prompt_text = re.sub(r'\n{3,}\Z', '\n\n', prompt_text)        

        inference_args["temperature"] = cur_temperature

        if len(prompt_text) < 8:
            print(f"PROMPT EMPTY: {prompt_text}")
            breakpoint()

        try:
            next_para = generator(prompt_text, 
                        stop_sequence="\n\n", 
                        return_full_text = False,
                        **inference_args)
        except IndexError:
            next_para = generator(prompt_text[256:], 
                        stop_sequence="\n\n", 
                        return_full_text = False,
                        **inference_args)
        finally:
            print(next_para)
        
        next_para = next_para[0]["generated_text"]
        next_para = clean_output(next_para)
        letters = re.findall(r"[a-zA-Z]", next_para)
        rejects = REJECT_LIST


        reject_reason = None
        if len(letters) < 1 or any(map(lambda x: x in next_para, rejects)) or wordfilter.blacklisted(next_para):
            if len(letters) < 1:
                reject_reason = "NO LETTERS"
            if any(map(lambda x: x in next_para, rejects)):
                reject_reason = "MALORM"
            if wordfilter.blacklisted(next_para):
                reject_reason = "BADWORD"

        with open(f"output/novel_prompts_{str(novel_id)}.jsonl", "a+") as f:
            f.write(json.dumps({"reject": reject_reason, "prompt": prompt_text, "result": next_para}))
            f.write("\n")
        if debug:
            print(len(next_para))

        if len(letters) < 1 or any(map(lambda x: x in next_para, rejects)) or wordfilter.blacklisted(next_para):
            print("REJECTION:")
            if len(letters) < 1:
                print("\tNO LETTERS")
            if any(map(lambda x: x in next_para, rejects)):
                print("\tMALORM")
            if wordfilter.blacklisted(next_para):
                print("BADWORD")
            cur_temperature += 0.03
        else:
            # if next_para.endswith("\n") and len(chapter_body) > 2 and chapter_body[-2] != "\n":
            #     # chapter_body += [next_para]
            #     next_para = next_para.rstrip(next_para)
            if "\n" == next_para or "\n\n" == next_para:
                pass
            else:
                if len(next_para.strip()) > 8 and (not next_para.startswith("CHAPTER ")) and (not ("[Illustration" in next_para)):
                    next_para = re.sub(r'(\n) +\Z', r'\1', next_para)
                    next_para = re.sub(r'\n{3,}\Z', '\n\n', next_para)
                    next_para = re.sub(r'.\' \'', '.\'\n\n\'', next_para)
                    next_para = re.sub(r'." "', '."\n\n"', next_para)

                    chapter_body += [intro + next_para]
                    chapter_text = "".join(chapter_body)
                    last_para = chapter_text.split("\n")[-1].strip()
                    is_dialogue = False
                    is_dialogue = last_para.startswith("\"") # is dialogue
                    if (next_para.strip().endswith(".") and False == is_dialogue) or next_para.strip().endswith(".\""):
                        chapter_body += ["\n\n"]
                    else:
                        if count_words(last_para) > paragraph_wc_limit and not is_dialogue:
                            final_chunk = chapter_body[-1]
                            final_chunk = final_chunk.rpartition(". ")
                            final_chunk = final_chunk[0] + ".\n\n" + final_chunk[2]
                            chapter_body[-1] = final_chunk
                    
                    chapter_text = "".join(chapter_body)
                    chapter_wc = count_words(chapter_text)
                    if chapter_wc > chapter_wc_limit:
                        if not is_dialogue:
                            final_chunk = chapter_body[-1]
                            final_chunk = final_chunk.rpartition(".")
                            final_chunk = final_chunk[0] + final_chunk[1]
                            chapter_body[-1] = final_chunk
                    stats += [{"temp": cur_temperature, "len": len(next_para)}]
                    with open(f"output/novel_wip_{str(novel_id)}.jsonl", "a+") as f:
                        f.write(json.dumps(stats))
                        f.write("\n")
                    if cur_temperature > temperature_baseline:
                        cur_temperature *= 0.9
                else:
                    cur_temperature += 0.0261

                
        keep_going += 1
        intro = ""

    print(stats)
    chapter_body_text = "".join(chapter_body)
    chapter_body_text = clean_chapter(chapter_body_text)
    return f"CHAPTER {to_roman(chapter_number)}: {chapter_title}\n\n" + "".join(chapter_body_text)




BOOK_TITLE = "THE CONCLUSION OF THE REVOLUTION: A NOVEL"


#BOOK_TITLE = generate_titles(generator, prefill=["To Kill a Mockingbird", "The Rise of Silas Lapham", "The Firm of Girdlestone (by Arthur Conan Doyle)", "The Sorrows of Satan; or, The Strange Experience of One Geoffrey Tempest, Millionaire (by Marie Corelli)", "McTeague: A Story of San Francisco", "A Week on the Concord and Merrimack Rivers"])
#print(BOOK_TITLE)

#BOOK_TITLE = BOOK_TITLE[-1]
BOOK_TITLE = "Mizzenmast Hill's Daughter, Mizzenmast Hill: The Murder o' Moby Dick"

toc, chapter_titles = generate_contents(generator, book_title = BOOK_TITLE, num_of_chapters=15)#, book_title = "THE CONCLUSION OF THE REVOLUTION: A NOVEL")

# toc = """*** TABLE OF CONTENTS ***

# CHAPTER I: THE BRITISH LAND IN THE FOUNTAIN.
# CHAPTER II: THE WATER-PLAN.
# CHAPTER III: THE PLOUGH AND THE MOSS.
# CHAPTER IV: THE CULTURE.
# CHAPTER V: THE BOAT AND THE HILL.
# CHAPTER VI: TOWN.
# CHAPTER VII: DOGS."""
# chapter_titles = ["THE BRITISH LAND IN THE FOUNTAIN.", "THE WATER-PLAN.", "THE PLOUGH AND THE MOSS.",
# "THE CULTURE.", "THE BOAT AND THE HILL.", "TOWN.", "DOGS."]

print("---")
print(toc)
print("---")
chap_num = 0
book_chapters = []
current_wc = 0
story_so_far = []
story_so_far = [toc + "\n\n---"]
    
for chap in chapter_titles:
    if not chap.startswith("ACT "):
        chap_num += 1
        new_chapter_body = generate_chapter(
            chap, story_so_far, 
            chapter_number=chap_num, 
            book_title=BOOK_TITLE, 
            chapter_wc_limit=3000, 
            max_para_in_chapter=120,
            toc_text= "CONTENTS\n\n" + toc.partition("CONTENTS")[2].strip())
        story_so_far += [new_chapter_body]
        print(new_chapter_body)
        print("--------------")
        book_chapters += [
            {
                "title": chap,
                "body": new_chapter_body
            }
        ]
        # if chap_num > 3:
        #     quit()
    current_wc = sum(map(lambda x: count_words(x["body"]), book_chapters))
    print(f"Current wordcount: {current_wc}")
    if current_wc > 50000:
        break

print(book_chapters)
novel_id_inish = time.time()
with open(f"output/novel_{str(novel_id)}.txt", "w") as f:
    f.write(BOOK_TITLE)
    f.write("\n\n")
    f.write(toc)
    f.write("\n\n* * *\n\n")
    for ch in book_chapters:
        #f.write(ch["title"])
        #f.write("\n\n")
        body_text = textwrap.fill(ch["body"], break_long_words=True)
        f.write(body_text)
        f.write("\n\n")

print(f"\n\nRunning time: {novel_id_inish - novel_id}, total wordcount: {current_wc}")