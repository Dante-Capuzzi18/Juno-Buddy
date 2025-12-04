import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer #GPT2.0-large
import re
import time
import pyttsx3
import speech_recognition as sr #not offline program
import os
import pygame
from mutagen import File
import random

# This program is a conversational bot that I made using various AI models and other software.
# His name is Juno and he has the ability to process commands and will make up an answer using 
# chatGPT-2_large if he doesn't know what else to say. 

# -- Initializing Modules --
def InitializeModules():
    #loading model and switching to the GPU if possible
    global tokenizer, gpt_model, device
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2-large')
    gpt_model = GPT2LMHeadModel.from_pretrained('gpt2-large')
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpt_model = gpt_model.to(device)

    # Initialize the TTS engine and settings
    global engine
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)
    engine.setProperty('volume', 0.9)

    #Initialize speech recognizer
    global recognizer
    recognizer = sr.Recognizer()

    #Initialize audio mixer
    global pygame
    pygame.mixer.init()

    #conversation log
    global conversationLog
    conversationLog = ["", "", "", ""] # User, Juno response, etc

# -- Getting Prompt from Data -- 
def ConstructPrompt(speechData):
    #constructing initial prompt
    prompt = "\nI am Juno."
    prompt += "\nI like beer, Michelob is my favorite. "
    prompt += f'\nI say, "Hello World!"'

    # - Conversation Log and Speech Detection -
    prompt += "\nI am having a conversation with my friend that goes like this:"
    if conversationLog[0] != "":
        prompt += f'\nFriend: "{conversationLog[0]}"'
        prompt += f'\nJuno: "{conversationLog[1]}"'
    if conversationLog[2] != "":
        prompt += f'\nFriend: "{conversationLog[2]}"'
        prompt += f'\nJuno: "{conversationLog[3]}"'
    prompt += f'\nFriend: "{speechData}"'
    prompt +=  f'\nJuno: '

    return prompt

def StoreConversationLog(speechData, response):
    #filling 0/1 if theyre empty, then 2/3, then filtering out the oldest message
    if conversationLog[0] == "":
        conversationLog[0] = speechData
        conversationLog[1] = response
    elif conversationLog[2] == "":
        conversationLog[2] = speechData
        conversationLog[3] = response
    else:
        conversationLog[0] = conversationLog[2]
        conversationLog[1] = conversationLog[3]
        conversationLog[2] = speechData
        conversationLog[3] = response

# -- Generating Message from Prompt --
def GenerateOutputMessage(prompt, speechData, queueMessage):
    print("Generating fallback response, this may take soem time...")
    SayMessage("Hmmm, let me think...")
    InitializeModules()

    start = time.time()
    #generate a text response using GPT2 model
    inputs = tokenizer.encode(prompt, add_special_tokens=False, return_tensors="pt").to(device)
    outputs = gpt_model.generate(
        inputs,
        max_length=25 + len(inputs[0]),
        temperature=0.7,
        top_k=0,
        top_p=0.9,
        repetition_penalty=1.2,
        do_sample=True,
        num_return_sequences=5,
    )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True, clean_up_tokenization_spaces=False)
    response = text[len(prompt):].strip()
    end = time.time()

    #print time, the full response
    print("\n###\n")
    print(end - start)
    print("\n###\n")
    print(response)
    print("\n###\n")

    # - Response Cleaning - 
    #set pattern for quoted messages
    pattern = r'"(.*?)"'
    matches = re.findall(pattern, response)
    quoteStore = ""
    #will say the response if it has no quotes, and only the quoted responses if it does
    if len(matches) == 0:
        print(f'No quotes detected, printing full response:\n {response}')
        #responseQueue.put((3, "message", response))
        quoteStore = f'{response}. '
    else:
        #will say all blocks of double quotes in the response
        for quoted in matches:
            print('\n' + quoted)
            quoteStore += f'{quoted}. '
    # will store the appropriate responses to the conversation log
    if quoteStore != "": StoreConversationLog(f'{speechData}. ', quoteStore)

    SayMessage(quoteStore)

    print("\n###\n")

# -- Speech Recognition --
def ListenForSpeech():
    # Use the default microphone as the audio source
    with sr.Microphone() as source:
        print("Please say something...")
        # Adjust for ambient noise and capture the audio
        recognizer.adjust_for_ambient_noise(source, duration=0.2)
        audio = recognizer.listen(source)

        try:
            # Use Google Web Speech API to recognize the audio
            text = recognizer.recognize_google(audio)
            print("You said: " + text)
            return text
        except sr.UnknownValueError:
            print("Sorry, I could not understand your speech.")
        except sr.RequestError:
            print("Sorry, my speech service is down.")
        
        return None

# -- Direct Responses --
def SayMessage(messageStr):
    engine.say(messageStr)
    engine.runAndWait()

def PlayAudioFile(filePath):
    # Load and play your audio file 
    pygame.mixer.music.load(filePath)
    pygame.mixer.music.play()

    # Keep the script running until the audio finishes
    while pygame.mixer.music.get_busy():
        pygame.time.Clock().tick(100)

# -- Main Loop --
def MainLoop():
    print("Loading...")

    #initialize chatGPT, ttsEngine, speechRecognition, etc
    InitializeModules()
    print("Program successfully initialized!")
    SayMessage("Starting Program")

    #run main functions continuously
    while True:

        #then listen for speech and if detected, generate a prompt and ask GPT for a response
        recognizedSpeech = ListenForSpeech()
        if recognizedSpeech:
            print("Recognized:", recognizedSpeech)
            # -- Commands List --
            #all commands should execute their responses immediately
            # - Command Exit - 
            if "command exit" in recognizedSpeech.lower():
                print("'Command Exit' detected. Exiting program...")
                SayMessage("Exiting Program")
                break
            if "command quiet" in recognizedSpeech.lower():
                print("'Command Quiet' detected. Terminating responses...")
                break
            # - Command Buttcheeks - 
            if "command buttcheeks" in recognizedSpeech.lower() or "command butt cheeks" in recognizedSpeech.lower():
                print("'Command Buttcheeks' detected. Saying 'buttcheeks' message...")
                SayMessage("Buttcheeks Buttcheeks Buttcheeks Buttcheeks Buttcheeks")
                continue
            # - Command Bark - 
            if "command bark" in recognizedSpeech.lower():
                print("'Command Bark' detected. Playing audio file...")
                PlayAudioFile("C:/Users/Dante/Desktop/Coding_Projects/Object_Detection/AudioFiles/dog-barking-101729.mp3")
                continue
            # -- Command Random Number --
            if "command random number" in recognizedSpeech.lower():
                random_number = random.randint(-10000, 10000)
                if random_number == 0:
                    SayMessage("Golden Reward")
                else:
                    SayMessage(random_number)
                continue

            # - Juno Questions - 
            #all questions should add their responses to the priority queue
            # - Tell Me a Joke - 
            if "joke" in recognizedSpeech.lower():
                #generating an output message via gpt2 and then the ba-dum-chsss audio file 
                GenerateOutputMessage(f'Tell me a joke:"', "", "")
                PlayAudioFile("C:/Users/Dante/Desktop/Coding_Projects/Object_Detection/AudioFiles/badum-tss.mp3")
                continue
            # - Play a Song - 
            if "song" in recognizedSpeech.lower():
                #getting the full path the the audio file and playing song from response queue
                folderPath = "C:/Users/Dante/Desktop/Coding_Projects/Object_Detection/MusicFiles"
                files = [f for f in os.listdir(folderPath) if os.path.isfile(os.path.join(folderPath, f))]
                PlayAudioFile(os.path.join(folderPath, random.choice(files)))
                continue

            # - Fallback Response - 
            #generate an output message if you don't know what else to say
            GenerateOutputMessage(ConstructPrompt(recognizedSpeech), recognizedSpeech, "")

#run main with process guard
if __name__ == "__main__": MainLoop()