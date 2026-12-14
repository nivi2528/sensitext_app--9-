import os
import re
import json
import pickle
import logging
import numpy as np
import pandas as pd
from datetime import datetime
from flask import Flask, render_template_string, request, jsonify
from flask_cors import CORS

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = os.getcwd()
DATA_DIR = os.path.join(BASE_DIR, "emotion_data")
os.makedirs(DATA_DIR, exist_ok=True)

MODEL_PATH      = os.path.join(DATA_DIR, "emotion_model.pkl")
VECTORIZER_PATH = os.path.join(DATA_DIR, "vectorizer.pkl")
ENCODER_PATH    = os.path.join(DATA_DIR, "label_encoder.pkl")
STATS_PATH      = os.path.join(DATA_DIR, "model_stats.json")

EMOTIONS = ["joy", "sadness", "anger", "fear", "love", "surprise"]
EMOTION_COLORS = {
    "joy": "#FFD93D", "sadness": "#6C9BD1", "anger": "#FF6B6B",
    "fear": "#9B59B6", "love": "#FF69B4", "surprise": "#00D9FF"
}
EMOTION_EMOJIS = {
    "joy": "😊", "sadness": "😢", "anger": "😠",
    "fear": "😨", "love": "❤️", "surprise": "😲"
}

# ============================================================================
# DATASET — 150 samples per emotion = 900 total
# ============================================================================
def create_enhanced_dataset():
    sample_data = {
        "joy": [
            "I am so happy today!", "This is the best day of my life!", "I feel amazing and full of energy!",
            "I am delighted beyond words!", "I feel thrilled and ecstatic!", "What a wonderful day this is!",
            "I am cheerful and bursting with excitement!", "I feel proud of everything I accomplished!",
            "I am grateful and blessed today!", "This is absolutely fantastic news!",
            "I cannot stop smiling and laughing!", "I am celebrating my success right now!",
            "Everything is going wonderfully well!", "I feel joyful and content inside!",
            "I am overjoyed and extremely happy!", "This achievement fills me with pride!",
            "I feel blessed and grateful for everything!", "My heart is singing with happiness!",
            "I am elated and full of positive energy!", "This is a dream come true for me!",
            "I am beaming with happiness and pride!", "What a glorious and wonderful moment!",
            "I feel ecstatic about this incredible news!", "I am floating on pure joy right now!",
            "This wonderful surprise has made my day!", "I am thrilled and absolutely delighted!",
            "I feel cheerful, happy, and full of life!", "I am rejoicing at this fantastic outcome!",
            "My spirits are soaring with happiness!", "I feel jubilant and incredibly happy!",
            "I passed my exam with excellent results!", "We won and I am so incredibly happy!",
            "I got the job offer and I am thrilled!", "My project succeeded and I am proud!",
            "I achieved my goal and feel fantastic!", "I am celebrating this wonderful victory!",
            "My hard work paid off beautifully!", "Everything I hoped for came true today!",
            "I am so happy I could dance all day!", "This is the happiest I have ever felt!",
            "Life is wonderful and full of joy!", "I woke up feeling incredibly happy today!",
            "I am grateful for every happy moment!", "This positive news made my entire week!",
            "I feel completely satisfied and happy!", "My heart is overflowing with happiness!",
            "I am laughing and smiling nonstop today!", "What a beautiful and joyful day this is!",
            "I feel unstoppable, happy, and confident!", "This is such a wonderful time in my life!",
            "I am incredibly lucky and deeply thankful!", "Everything went right today and I am happy!",
            "I am so proud of what I have achieved!", "This happy moment fills my heart completely!",
            "Life is treating me wonderfully and I am grateful!", "I am on top of the world today!",
            "I feel cheerful and energetic right now!", "Today has been an absolute joy for me!",
            "I am happy and I want to share it with everyone!", "What an amazing and fulfilling day!",
            "I feel fantastic, happy, and nothing can stop me!", "This victory tastes incredibly sweet!",
            "I am celebrating because everything is going great!", "What a beautiful thing joy is!",
            "I feel warm, happy, and wonderfully content!", "Today exceeded every expectation I had!",
            "I am grinning from ear to ear with happiness!", "This happy positive energy is contagious!",
            "I feel light, free, and wonderfully happy!", "The best things in life are happening to me!",
            "I am so content and deeply satisfied today!", "Every single moment today was filled with joy!",
            "I cannot stop feeling grateful and happy!", "This is a golden joyful moment I will never forget!",
            "I am radiating happiness and positive energy!", "I feel complete, happy, and truly blessed!",
            "I am delighted by how perfectly everything worked out!", "Today is a happy wonderful day!",
            "I feel thrilled and grateful for this opportunity!", "I am cheering and celebrating right now!",
            "What a happy and spectacular outcome this was!", "I feel joyful and alive like never before!",
            "I am grateful, happy, and completely at peace!", "This cheerful feeling just will not quit!",
            "I am so pleased with everything that has happened!", "Life feels happy, bright, and beautiful!",
            "I am thrilled beyond measure at this happy result!", "Today I feel happy and totally unstoppable!",
            "I woke up this morning feeling joyful and energized!", "I am beaming with pride and happiness!",
            "What a fantastic happy surprise this turned out to be!", "I am shouting with joy right now!",
            "I feel delighted and grateful for every happy moment!", "This is the most happy I have ever been!",
            "I am so excited and happy I can barely contain myself!", "Joy is filling every part of my soul!",
            "I feel incredibly happy and proud of myself today!", "What a joyful and celebratory day this is!",
            "I am happy, thrilled, and grateful all at once!", "Today was perfectly wonderful and happy!",
            "I feel like the happiest person alive right now!", "My heart is bursting with joy and gratitude!",
            "I am celebrating this happy success with everything I have!", "What a glorious happy day!",
            "I feel so happy that tears of joy are streaming down my face!", "This joy is truly indescribable!",
            "I am overjoyed, grateful, and incredibly happy today!", "Life is beautiful and I am very happy!",
            "I feel cheerful and happy every single moment today!", "I am thrilled to be alive and happy!",
            "Everything in my life is going wonderfully happy right now!", "I am so happy and content today!",
            "I feel blessed, joyful, and wonderfully happy inside!", "What a happy, wonderful, joyful day!",
            "I am celebrating every happy moment with pure gratitude!", "Today fills me with so much happiness!",
            "I feel so happy, proud, and grateful for all of this!", "Joy and happiness surround me today!",
            "I am thrilled, delighted, and completely overjoyed today!", "What a wonderfully happy outcome!",
            "I feel happy and blessed beyond what words can describe!", "I am joyful and grateful today!",
            "I am celebrating this happy milestone with a full heart!", "Life is happy and I am grateful!",
            "I feel ecstatic, happy, and completely overjoyed right now!", "This is pure happiness!",
            "I am grateful, happy, and living my best joyful life!", "Today I am the happiest person alive!",
            "I feel so wonderfully happy and grateful right now!", "I am thrilled and happy beyond belief!",
            "I am celebrating because today is a perfectly happy day!", "Joy and gratitude fill my heart!",
            "I feel happy and cheerful in a way I cannot even explain!", "I am joyfully happy today!",
            "I am overjoyed, happy, and grateful for this beautiful day!", "Today is my happy day!",
            "I feel so much happiness I could burst with joy and gratitude!", "I am blissfully happy!",
            "I am rejoicing, happy, and celebrating every joyful moment!", "What a day full of happiness!",
            "I feel cheerful, thankful, and enormously happy today!", "I am happy and nothing can change that!",
            "I am so happy and thrilled that I want to jump for joy!", "This is my happiest moment ever!",
            "I am grateful, joyful, and delightfully happy right now!", "Today brims with happiness for me!",
            "I feel so happy and alive that everything feels wonderful!", "I am radiantly happy today!",
            "I am cheering with happiness and gratitude in my heart!", "This day made me truly happy!",
            "I feel happy, proud, and deeply grateful for everything!", "I am filled with enormous happiness!",
            "I am so delighted and happy it feels like a beautiful dream!", "Joy has found me today!",
        ],
        "sadness": [
            "I feel so lonely and deeply sad today.", "This heartbreaking news has shattered me completely.",
            "I miss you more than words can ever express.", "Everything around me feels empty and hollow.",
            "I cannot stop crying no matter how hard I try.", "Life feels completely meaningless today.",
            "I am disappointed, broken, and deeply hurt inside.", "This devastating loss is truly unbearable.",
            "I feel so depressed and utterly alone right now.", "Nothing brings me any joy or happiness anymore.",
            "My aching heart is filled with grief and sorrow.", "I feel completely abandoned and deeply alone.",
            "This crushing emptiness is consuming me entirely.", "I am drowning in overwhelming sorrow today.",
            "Everything around me seems hopeless and dark.", "I cannot shake this deep unbearable sadness.",
            "The pain inside me feels completely overwhelming.", "I feel utterly lost, broken, and alone.",
            "My tears won't stop flowing no matter what I do.", "This grief is far too heavy to bear.",
            "I am struggling desperately to find any meaning.", "Darkness and gloom surround my every thought.",
            "I feel utterly defeated and completely broken inside.", "This heavy melancholy simply won't lift.",
            "My soul feels unbearably heavy with sadness.", "I am trapped in deep despair right now.",
            "Nothing in life makes any sense to me anymore.", "I am suffocating under the weight of sadness.",
            "This painful void inside me is completely unbearable.", "I feel invisible, forgotten, and alone.",
            "I lost someone I loved so dearly and deeply.", "They are gone forever and will never return.",
            "This failure has hurt me deeply and completely.", "All of my dreams lie completely shattered.",
            "I let down everyone who depended on me.", "Absolutely nothing has gone according to plan.",
            "I am so deeply disappointed and ashamed of myself.", "This painful rejection stings terribly.",
            "I feel like completely giving up on everything.", "I wish I could somehow turn back time.",
            "I deeply regret not saying my proper goodbye.", "If only everything could have been different.",
            "I miss the beautiful days that have passed me by.", "Sad memories haunt and follow me everywhere.",
            "I cannot stop grieving over everything I have lost.", "Everything around me reminds me of sadness.",
            "There is a deep hollow emptiness inside my chest.", "I cannot find a single reason to smile today.",
            "The whole world appears grey and colorless to me.", "I mourn what I can never get back again.",
            "This heartache and grief will simply never end.", "I feel completely defeated and utterly worn out.",
            "Nobody understands the depth of my pain and hurt.", "I carry a crushing weight I cannot set down.",
            "Every single day feels harder and sadder than the last.", "I want to cry but no tears will come.",
            "I am completely exhausted from feeling so sad constantly.", "Sadness has become my companion always.",
            "I feel completely numb and disconnected from everything.", "There is no light at the end of this.",
            "I grieve deeply and quietly in complete loneliness.", "Everything I ever loved is now gone forever.",
            "I feel like a hollow empty shell of my former self.", "The painful silence is completely overwhelming.",
            "I cannot shake this deep overwhelming sense of loss.", "My poor broken heart will never fully heal.",
            "I wake up every single morning feeling empty inside.", "There is no joy left in anything at all.",
            "I am overwhelmed by a deep sadness I cannot name.", "The world has moved on completely without me.",
            "Everything around me feels distant and unreachable.", "I cry on the inside each and every day.",
            "This crushing loneliness is slowly eating me alive.", "I feel like nobody cares if I even exist.",
            "I have completely lost all my motivation and hope.", "Life has become a burden I can barely carry.",
            "I am drowning in my own dark and sorrowful thoughts.", "Every memory makes me feel worse than before.",
            "I feel completely disconnected from all those around me.", "Nothing will ever be the same again.",
            "I am silently and painfully falling apart inside.", "This deep pain never seems to fade away.",
            "I feel utterly forgotten and completely overlooked.", "My poor shattered heart is broken completely.",
            "I feel like a ghost drifting through my own sad life.", "Waves of sadness hit me throughout each day.",
            "I am so tired of pretending that everything is okay.", "Something broken inside me cannot be fixed.",
            "I feel like the entire world is against me right now.", "I just desperately want the pain to stop.",
            "I miss the beautiful version of my life that once was.", "I cannot recall the last time I felt happy.",
            "This emptiness inside simply cannot be filled at all.", "I feel completely adrift and without purpose.",
            "I am hurting deeply in ways I cannot put into words.", "Happiness feels like it has abandoned me.",
            "I wake up hoping to feel better but nothing changes.", "I feel profoundly and deeply sad inside.",
            "My heart aches with grief that never fully goes away.", "I cry myself to sleep most every night.",
            "I feel broken, lonely, and completely without hope.", "This sadness wraps around me like darkness.",
            "I am grieving silently while pretending to be fine.", "The loneliness I feel is absolutely crushing.",
            "I feel lost in a fog of sadness and deep despair.", "My tears fall silently when nobody is watching.",
            "I am carrying heartbreak that nobody can see at all.", "This sadness feels permanent and endless.",
            "I feel like sadness has become my permanent state.", "There is no escaping this deep inner sadness.",
            "I mourn every single day for what I have lost.", "I feel hopeless, heartbroken, and completely sad.",
            "Sadness overwhelms me in every quiet moment I have.", "I am broken by a grief that will not end.",
            "I feel like my heart is permanently cracked open wide.", "This aching sadness is my constant shadow.",
            "I am devastated, heartbroken, and completely alone now.", "Nothing eases the sadness inside me.",
            "I feel hollowed out by grief and deep loneliness.", "My saddest days outnumber all my happy ones.",
            "I am drowning in waves of grief and heartbreak daily.", "This sadness is slowly swallowing me whole.",
            "I feel so sad that getting out of bed is impossible.", "My heart is heavy with endless sorrow.",
            "I am consumed by a sadness I cannot shake or escape.", "This despair feels completely permanent.",
            "I feel so deeply sad and utterly alone in the world.", "Grief and sorrow define my every waking hour.",
            "I am broken by sadness I did not know was possible.", "This sadness is more than I can carry alone.",
            "I feel defeated, sad, and completely hopeless today.", "My heart weeps even when my eyes cannot.",
            "I am overwhelmed by sadness at every single moment.", "This loneliness and grief have broken me.",
            "I feel utterly hopeless and sad beyond all repair.", "My sadness is deep, dark, and very real.",
            "I am crushed under the unbearable weight of my grief.", "This sadness has completely stolen my joy.",
            "I feel so sad I can barely breathe or function at all.", "I am shattered by heartbreak and loss.",
            "I am grieving the life I once had and have now lost.", "This sadness never really goes away.",
            "I feel broken by sadness in the very core of my soul.", "My heart is full of sorrow every day.",
        ],
        "anger": [
            "I am absolutely furious and seething with rage right now!", "This outrageous behavior is completely unacceptable!",
            "How dare you do something so cruel and disrespectful!", "I am livid and boiling with pure rage!",
            "This infuriating situation makes me absolutely furious!", "I cannot believe this betrayal happened to me!",
            "Stop lying to me right now, I am furious with you!", "This is completely outrageous and unacceptable!",
            "I am utterly fed up with all of this nonsense!", "You have absolutely no right to treat me this way!",
            "This situation is completely and utterly infuriating!", "My blood is boiling with uncontrollable rage!",
            "This terrible injustice is absolutely intolerable!", "I am seething with rage and fury right now!",
            "This outrageous behavior is far beyond frustrating!", "I have had more than enough of this!",
            "You have completely crossed every line there is!", "This disrespect I feel is totally unforgivable!",
            "I am absolutely livid and furious about all of this!", "How could you possibly be so careless!",
            "This infuriating situation is driving me completely crazy!", "I am absolutely incensed by this!",
            "This disgraceful behavior is completely unacceptable!", "I am sick and tired of all this nonsense!",
            "This is absolutely the very last straw for me!", "You are pushing every limit I have!",
            "I demand a proper explanation right now!", "This gross negligence is completely appalling!",
            "I will absolutely not tolerate this any longer!", "You lied directly to my face and I am furious!",
            "This terrible betrayal cuts me incredibly deeply!", "I trusted you completely and you failed me!",
            "This is a complete and total violation of my trust!", "You broke every promise you ever made to me!",
            "This disgusting unfairness makes me absolutely furious!", "How dare you manipulate me like this!",
            "You are being deliberately and cruelly hurtful!", "This vile deception makes me absolutely furious!",
            "Your inexcusable rudeness is completely unforgivable!", "Show some basic respect right now!",
            "Your terrible attitude is completely unacceptable!", "Stop being so thoughtless and inconsiderate!",
            "Your offensive behavior is absolutely outrageous!", "This insufferable arrogance makes me furious!",
            "I absolutely cannot stand this infuriating situation!", "You make me absolutely and completely furious!",
            "This maddening situation has pushed me over the edge!", "I am completely outraged by what just happened!",
            "You have crossed absolutely every single line there is!", "I cannot believe this disrespect I am receiving!",
            "Your outrageous behavior has made me absolutely furious!", "I am shaking with uncontrollable rage right now!",
            "How can you be this thoughtless, cruel, and disrespectful?", "I am done being pushed around by you!",
            "You have abused my trust for the very last time ever!", "This treatment is completely intolerable!",
            "I absolutely refuse to be treated this way any longer!", "You owe me a real apology right now!",
            "I am furious at this terrible injustice I am facing!", "You have pushed me to my absolute breaking point!",
            "You have taken advantage of me for the last time!", "I am furious and I absolutely have every right to be!",
            "How dare you speak to me with that disrespectful tone!", "I am disgusted by your outrageous behavior!",
            "You have made me the most furious I have ever been!", "This incompetence is completely infuriating!",
            "I am raging inside and I absolutely cannot calm down!", "Your actions have real consequences!",
            "I have completely lost all patience with you entirely!", "This toxic behavior must stop immediately!",
            "I am so furious I can barely think straight right now!", "You never accept responsibility for anything!",
            "This constant disrespect is making me absolutely furious!", "You push all of my buttons constantly!",
            "I am tired of being ignored and completely disrespected!", "Your lies are completely unforgivable to me!",
            "I want absolutely nothing to do with you after this!", "You have made a real enemy of me today!",
            "This betrayal fills me with completely white hot rage!", "I am absolutely livid beyond all possible words!",
            "You have gone way too far this time and I am done!", "My fury and anger are completely justified!",
            "I cannot forgive this level of outrageous disrespect!", "You are the most infuriating person I know!",
            "This situation has pushed me to my absolute limit!", "I am furious and I will not be silenced!",
            "You need to face real consequences for what you did!", "I am seething with completely righteous anger!",
            "How could you do something this incredibly cruel?", "I am done tolerating this terrible behavior!",
            "This injustice makes my blood boil with absolute rage!", "I have never been this furious in my life!",
            "You have violated my trust in the most terrible way!", "I am burning with fury and total frustration!",
            "Stop making excuses and take some real responsibility!", "I am so furious I could absolutely scream!",
            "Your behavior is outrageous and I am absolutely furious!", "I am enraged by this complete injustice!",
            "This situation makes me want to explode with fury!", "I am absolutely disgusted and furious right now!",
            "Your disrespect has made me furious beyond all words!", "I am outraged at this terrible treatment!",
            "How dare you treat me with such complete disrespect!", "I am raging with fury at your betrayal!",
            "This is the most outrageous thing that has ever happened!", "I am furious and I will not forget this!",
            "Your behavior is completely disgusting and infuriating!", "I am seething with rage at your actions!",
            "This betrayal has made me absolutely furious with you!", "I am so mad I cannot stop shaking!",
            "I am enraged, furious, and absolutely outraged today!", "Your disrespect has pushed me too far!",
            "This infuriating injustice fills me with absolute rage!", "I am completely furious about this!",
            "I am livid, outraged, and absolutely furious right now!", "Your behavior has made me so angry!",
            "This outrageous betrayal has filled me with pure rage!", "I am furious beyond all measure today!",
            "I am seething with fury at your completely wrong actions!", "Your lies make me absolutely furious!",
            "I am absolutely outraged and disgusted by your behavior!", "I am furious and you deserve to know it!",
            "This terrible betrayal has left me absolutely furious!", "I am raging with justified anger right now!",
            "Your disrespect and rudeness have made me absolutely furious!", "I am outraged beyond all belief!",
            "I am completely furious at the injustice of this situation!", "Your betrayal enrages me completely!",
            "This outrageous behavior has pushed me to absolute fury!", "I am livid and I demand better treatment!",
            "I am so furious that I cannot even form the right words!", "Your actions fill me with complete rage!",
            "I am enraged by your terrible disrespectful behavior!", "I am furious and I will not stand for this!",
            "This injustice has made me absolutely seething with rage!", "I am furious and you need to know it!",
            "I am absolutely livid and outraged by what you have done!", "Your betrayal makes me furious always!",
            "I am furious, enraged, and completely outraged by you!", "Your cruelty fills me with absolute rage!",
        ],
        "fear": [
            "I am absolutely terrified of what might happen next.", "This situation fills me with pure dread and terror.",
            "I am so scared and afraid I can barely move at all.", "I am panicking and feel completely helpless right now.",
            "This overwhelming anxiety is paralyzing me completely.", "I feel dread and horror deep inside my soul.",
            "I am trembling with terror and cannot calm myself down.", "This nightmare scenario has become my reality.",
            "I am horrified and petrified by what is happening.", "The fear inside me is completely overwhelming.",
            "I feel a terrifying sense of impending doom right now.", "I am scared and cannot stop my body from shaking.",
            "This phobia controls my entire life with total terror.", "I am dreading what is coming next with horror.",
            "My heart races with pure terror and absolute dread.", "I am frozen in fear and cannot move at all.",
            "Horrifying nightmares keep haunting me every night.", "This crippling anxiety will simply not leave me.",
            "I feel overwhelming dread that I cannot escape at all.", "I am terrified and shaking uncontrollably.",
            "Everything around me feels dangerous and threatening.", "I am scared, anxious, and feeling very helpless.",
            "I feel trapped with absolutely nowhere safe to go.", "This horrible fear is completely paralyzing me.",
            "I am scared that my worst nightmare will come true.", "This terror is slowly consuming my entire life.",
            "I feel a constant horrifying sense of impending danger.", "My anxiety is spiraling completely out of control.",
            "I am terrified of what the uncertain future will bring.", "This overwhelming dread follows me everywhere.",
            "Something terrible is about to happen and I am scared.", "I cannot stop worrying no matter what I do.",
            "The terror is so intense that I can barely even breathe.", "I am scared in a way I cannot fully describe.",
            "My trembling hands and racing heart betray my terror.", "Fear is keeping me awake every single night.",
            "I feel paralyzed by all the things that could go wrong.", "This terrifying phobia controls every part of me.",
            "I am too scared to even step outside my own home.", "My worst fears feel dangerously close to real.",
            "Nausea and dizziness overwhelm me from sheer anxiety.", "I am terrified of being hurt all over again.",
            "This horrible dread sits in my stomach all day long.", "I am too scared to even move right now.",
            "Every dark shadow around me feels like a real threat.", "I cannot stop imagining the absolute worst.",
            "I am afraid everything is about to completely fall apart.", "Fear has taken over every part of my body.",
            "I feel trapped with nowhere safe to run or hide.", "I am scared and feel completely and utterly helpless.",
            "This terrible anxiety makes it impossible to concentrate.", "Terrifying thoughts I cannot control fill my mind.",
            "I am so afraid of what tomorrow might possibly bring.", "This constant frightening fear is exhausting me.",
            "Danger lurks around every single corner for me.", "My heart pounds with fear and dread all day long.",
            "I am scared that I will never feel truly safe again.", "This severe anxiety is completely ruining my life.",
            "I feel threatened and unsafe absolutely everywhere I go.", "I cannot escape this terrible creeping horror.",
            "I am consumed by a terror I simply cannot rationalize.", "Everything frightens me and I hate feeling this way.",
            "I wake up in a complete and utter panic each night.", "I am terrified and I cannot calm myself at all.",
            "This fear is making me avoid everything that I love.", "I feel like the walls are closing in around me.",
            "My body feels completely tense and rigid from anxiety.", "I cannot shake this horrible feeling of doom.",
            "I am terrified of being left alone with my own thoughts.", "This fear is stealing every bit of my peace.",
            "I feel scared and vulnerable every single moment now.", "I live in a constant state of terrible fear.",
            "I am afraid my absolute worst nightmare is coming true.", "This fear now controls every decision I make.",
            "I feel a deep and terrifying dread I cannot shake off.", "My anxiety attacks leave me completely breathless.",
            "I am scared of being hurt and abandoned once again.", "This phobia is destroying my ability to live fully.",
            "I feel overwhelmed by terror that has no clear source.", "I am shaking and terrified every single day.",
            "I cannot escape the feeling that something terrible looms.", "My fear of failure paralyzes me completely.",
            "I feel anxious, scared, and completely afraid all the time.", "This dread never truly leaves me alone.",
            "I am terrified of losing everything I have worked for.", "This anxiety is stealing my peace of mind.",
            "I feel horrified and paralyzed by what might happen next.", "My fear grows stronger every single day.",
            "I am scared of what people might think or say about me.", "This terror feels like it will never end.",
            "I feel completely unsafe and constantly threatened.", "I am petrified and cannot stop the panic.",
            "This overwhelming anxiety controls my every waking thought.", "I am scared and I feel completely alone.",
            "I feel a terrible dread deep down in my very core.", "This fear is becoming impossible to manage.",
            "I am horrified by the terrifying thoughts inside my head.", "My anxiety feels completely out of control.",
            "I feel scared and unable to function because of fear.", "This terror is breaking me down piece by piece.",
            "I am so terrified that I cannot even think clearly.", "This dread has stolen my entire sense of safety.",
            "I feel anxious, afraid, and petrified all at once.", "This fear feels like it is everywhere around me.",
            "I am trembling with fear and cannot stop it at all.", "This anxiety is my constant terrifying companion.",
            "I feel completely trapped by my own overwhelming fear.", "I am scared of everything and feel helpless.",
            "This horrifying dread controls me from morning to night.", "I am afraid and I cannot find any comfort.",
            "I feel terrified of everything that could go wrong today.", "This fear is absolutely unbearable for me.",
            "I am panicking, scared, and completely overwhelmed by fear!", "I live in constant terror and dread.",
            "I feel so afraid I cannot eat, sleep, or think clearly.", "This anxiety has taken everything from me.",
            "I am petrified, trembling, and scared beyond all reason.", "My fear is real and it controls my life.",
            "I feel horrified by my own terrifying and dark thoughts.", "I am scared and I cannot find a way out.",
            "This terror sits deep in my chest every waking moment.", "I am afraid every second of every day.",
            "I feel scared, anxious, and full of terrible dark dread.", "This fear will not let me live my life.",
            "I am absolutely terrified and I cannot calm myself down!", "This dread is destroying me from inside.",
            "I feel afraid of things I cannot even properly name.", "My fear of the unknown is completely paralyzing.",
        ],
        "love": [
            "I love you with every single part of my heart and soul!", "You are my cherished soulmate and true love forever.",
            "I adore you completely and absolutely unconditionally!", "My devoted heart belongs entirely to you alone.",
            "I treasure every single precious moment I spend with you!", "You fill my heart with so much warmth and affection.",
            "I am deeply and completely in love with everything you are!", "You are my one true love and my greatest treasure.",
            "I cherish you deeply in a way I cannot fully describe!", "My affection for you grows stronger every single day.",
            "I am devoted to you with every fiber of my entire being!", "You are my sweetheart and my one true love.",
            "I love your warm, caring, and incredibly kind heart!", "My romantic feelings for you will last an eternity.",
            "I am fondly and deeply in love with your wonderful soul!", "You are my loving partner and my very best friend.",
            "I cherish every tender moment that we share together!", "My heart is completely full because of your love.",
            "I adore you and I am forever devoted to loving you!", "You are the warmth and joy of my entire life.",
            "I love you more deeply than any words could ever express!", "My heart beats only and always for you alone.",
            "I am completely smitten with your beautiful loving soul!", "You are my cherished forever love and companion.",
            "I treasure the deep romantic love we have built together!", "My devotion to you is total and truly everlasting.",
            "I feel so warmly and deeply in love with who you are!", "You are my sweetheart and my greatest blessing.",
            "I adore you with a love that will never ever fade away!", "My fondest affection belongs completely to you.",
            "I cherish our beautiful and deeply loving relationship!", "My heart overflows with love just thinking of you.",
            "I am devoted to you now and I will be forever always!", "You are my soulmate and my one true love.",
            "I love and cherish every single thing about who you are!", "My romantic love for you is completely eternal.",
            "I adore your warmth, your care, and your loving heart!", "You are my sweetheart and my forever person.",
            "I treasure you deeply and I love you unconditionally!", "My heart is yours now and it always will be.",
            "I am fondly and deeply in love with your caring nature!", "You are my beloved and my greatest joy in life.",
            "I love my wonderful family with my whole entire heart!", "My children are the greatest love of my entire life.",
            "I cherish my amazing and deeply caring friends so much!", "You are like my family and I adore you greatly.",
            "I am grateful and deeply fond of your warm presence!", "You are a wonderful, loving, and caring person.",
            "I love and value the deep bond we have built together!", "Thank you for always being there with your love.",
            "You bring warmth, joy, and love into every part of my life!", "I am so lucky to be loved by someone like you.",
            "I care deeply and fondly about this cause from my heart!", "I want to help others with love and compassion.",
            "My loving heart goes out to everyone who is suffering!", "I am filled with so much warm love for you.",
            "Every cherished day with you is a true gift from above!", "You are the most important person in my world.",
            "I fall deeper in love with you with every passing moment!", "My love for you grows stronger every single day.",
            "You are the very reason I smile every single morning!", "I cannot imagine my life without your sweet love.",
            "You have my whole devoted heart forever and always!", "Loving you is the very best thing I have ever done.",
            "You make absolutely everything in my life worth living!", "I am so grateful that you came into my loving life.",
            "You are my safe haven and my most cherished greatest joy!", "I love you more than any words can truly say.",
            "You are my warm sunshine on even the cloudiest dark days!", "I am completely and totally devoted to loving you.",
            "You are my most favorite and cherished person in the world!", "My love for you knows absolutely no limits at all.",
            "I would do absolutely anything in this world just for you!", "You make my heart feel so full and so complete.",
            "I am so lucky and blessed to have your wonderful love!", "Being with you truly feels like coming home to love.",
            "You are the most beautiful and loving soul I have ever known!", "I treasure every memory we have made with love.",
            "You are my loving anchor and my greatest source of strength!", "I love everything about who you truly are.",
            "My heart overflows with love every single time I think of you!", "You are my forever love and always.",
            "I am so deeply in love with everything wonderful that you are!", "You mean more to me than you will ever truly know.",
            "You have changed my entire life in the most beautiful loving way!", "I adore you completely and without condition.",
            "You are my peace, my warm joy, and my most cherished greatest love!", "I love and cherish our bond completely.",
            "My heart is full and complete only because of your sweet love!", "Loving you has made me a far better person.",
            "You are my devoted partner, my best friend, and my true love!", "I am blessed to have your love every day.",
            "You complete me in ways I never thought were even possible!", "I love you today, tomorrow, and always forever.",
            "You are the love of my life and my most cherished treasure!", "I am so grateful for your beautiful love.",
            "My love for you is deep, true, warm, and everlasting always!", "You are everything I ever hoped to find.",
            "I hold you with fondness and love in my heart every moment!", "You are my heart, my home, and my happiness.",
            "Every single day I love you more than I did the day before!", "You are the greatest love story of my life.",
            "I cherish, adore, and love you more than I can ever say!", "My devoted love for you fills every part of me.",
            "I am so warmly and deeply in love with your beautiful heart!", "You are my one true soulmate and love.",
            "I treasure your affection and your love more than anything!", "My heart beats with love only for you.",
            "I adore the warm, caring, and loving person that you are!", "You are my sweetheart, my love, my everything.",
            "I feel completely devoted and filled with love for you!", "My romantic love for you is real and everlasting.",
        ],
        "surprise": [
            "Wow I absolutely did not expect that to happen at all!", "What a completely shocking and stunning revelation!",
            "I cannot believe this actually happened to me!", "This is completely and totally unbelievable to me!",
            "I am utterly stunned and shocked by this unexpected news!", "What an absolutely unexpected turn of events this is!",
            "I am completely amazed and astonished by all of this!", "This totally caught me completely off guard!",
            "I never in a million years saw any of this coming!", "This is truly and absolutely astonishing to me!",
            "I am completely flabbergasted by this stunning news!", "What an absolutely incredible plot twist this is!",
            "My jaw just dropped completely open in total shock!", "This is completely and utterly beyond all belief!",
            "I am completely speechless with total and utter surprise!", "This is completely mind-blowing to me right now!",
            "I am utterly and completely taken aback by this news!", "What a complete and total shocker this has been!",
            "This unbelievable news has left me in complete shock!", "I am completely dumbfounded by what just happened!",
            "This completely and utterly surprised me beyond belief!", "I absolutely was not expecting this at all!",
            "What an absolutely shocking and stunning revelation this is!", "This is absolutely and completely shocking to me!",
            "I am completely blown away by this unexpected news!", "This is completely unprecedented and unbelievable!",
            "What a completely unforeseen and stunning event this is!", "This is truly remarkable and absolutely unexpected!",
            "I am completely astounded by what I just witnessed!", "This came completely and totally out of nowhere!",
            "I am completely gobsmacked by this stunning development!", "This completely defies all of my expectations!",
            "What a completely stunning and unexpected development!", "What a completely wonderful and pleasant surprise!",
            "I am so pleasantly and completely shocked by this news!", "This has completely exceeded every expectation I had!",
            "What an absolutely amazing and unexpected twist this is!", "This is so much better than I ever could have imagined!",
            "I am completely thrilled by this wonderful surprise!", "I am completely shocked and totally appalled!",
            "This is a completely terrible and unexpected surprise!", "I cannot believe this is actually really happening!",
            "This is so much worse than I ever possibly thought!", "I am completely and totally taken aback by this!",
            "Nobody could have possibly seen this coming at all!", "The results were completely and totally unexpected!",
            "I cannot believe what I am actually seeing right now!", "This is the very last thing I ever expected!",
            "I am absolutely and completely speechless and stunned!", "This completely blindsided me out of nowhere!",
            "I had absolutely no idea that this was even possible!", "My eyes went completely wide with total disbelief!",
            "This shocking revelation has left me completely speechless!", "I simply cannot process what just happened!",
            "This is so completely unexpected I do not know what to say!", "I am in complete and total shock right now!",
            "Nothing could have ever prepared me for this surprise!", "I am completely astonished beyond all comprehension!",
            "This is the most completely unexpected thing I have ever seen!", "I had to blink twice in complete disbelief!",
            "I never in a million years expected this shocking outcome!", "This unexpected twist has left me completely stunned!",
            "I am shaking my head in complete and utter disbelief!", "This shocking development has stunned me to my core!",
            "What just happened here is completely beyond all belief!", "I am completely floored by this incredible revelation!",
            "I had absolutely zero warning that any of this was coming!", "This surprise knocked me completely off my feet!",
            "I cannot even find the words to express my complete shock!", "This is so unexpected it almost feels completely unreal!",
            "I am completely thunderstruck by this sudden shocking development!", "My jaw is on the floor after hearing this!",
            "I absolutely did not see that coming from any direction!", "This shocking news has left me frozen completely in place!",
            "I cannot believe at all how everything turned out this way!", "What a completely jaw dropping moment this is for me!",
            "I am still trying to fully process what just happened here!", "This is beyond anything I could have possibly predicted!",
            "I am still completely reeling from this unexpected news!", "This surprise has completely changed everything instantly!",
            "I stand here in complete and total utter disbelief!", "This completely unexpected event has left me breathless!",
            "I am completely overwhelmed by the shock of this moment!", "This is without any doubt the biggest surprise ever!",
            "I cannot get over how completely shocking and sudden this is!", "I am utterly and completely astonished right now!",
            "I never expected life to throw me this kind of curveball!", "This has surprised me more than anything ever before!",
            "I am still blinking in complete disbelief at what happened!", "What an absolutely shocking and stunning surprise this is!",
            "I am completely caught off guard by absolutely all of this!", "This is so surprising I thought I must be dreaming!",
            "I am completely stunned and blown away by this news!", "This unexpected shock has left me completely speechless.",
            "I had absolutely no idea that this would ever happen!", "What a completely stunning and jaw-dropping surprise!",
            "I am completely reeling in shock and total disbelief!", "This is the most surprising thing I have ever seen.",
            "I never could have predicted this completely shocking outcome!", "I am astonished, stunned, and completely shocked!",
            "This shocking and unexpected news has left me breathless!", "I am in total disbelief at what just happened.",
            "I absolutely cannot believe how unexpected and shocking this is!", "What a completely stunning surprise this is!",
            "I am completely floored and astonished by this shocking news!", "This surprise has completely upended everything.",
            "I never saw this incredibly shocking surprise coming at all!", "I am utterly stunned and completely speechless.",
            "This completely unexpected and shocking event has changed everything!", "I am in absolute and total shock.",
            "I am completely stunned by this absolutely shocking revelation!", "This surprise has blown my mind completely.",
            "I had absolutely no warning of this completely shocking event!", "I am astonished beyond all possible belief.",
            "I am completely gobsmacked and stunned by this shocking news!", "This unexpected shock has floored me completely.",
            "I absolutely cannot process how completely shocking this is!", "What a stunning and completely unexpected surprise!",
            "I am completely overwhelmed and shocked by this unexpected news!", "This surprise has left me totally speechless.",
        ],
    }

    texts, labels = [], []
    for emotion, sentences in sample_data.items():
        texts.extend(sentences)
        labels.extend([emotion] * len(sentences))

    df = pd.DataFrame({"text": texts, "emotion": labels})
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    logger.info(f"Dataset: {len(df)} samples ({len(df)//len(EMOTIONS)} per emotion)")
    return df


# ============================================================================
# TEXT PREPROCESSOR
# ============================================================================
class TextPreprocessor:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        try:
            self.stop_words = set(stopwords.words('english'))
        except Exception:
            self.stop_words = set()
        keep = {'not', 'no', 'never', 'nothing', 'nowhere', 'neither',
                'nobody', 'none', 'very', 'really', 'so', 'too', 'quite', 'just'}
        self.stop_words -= keep
        self.contractions = {
            "can't": "cannot", "won't": "will not", "n't": " not",
            "'re": " are", "'ve": " have", "'ll": " will",
            "'d": " would", "'m": " am",
        }

    def preprocess(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r'http\S+|www\S+', '', text)
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'[@#]', '', text)
        for c, e in self.contractions.items():
            text = text.replace(c, e)
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        try:
            tokens = word_tokenize(text)
        except Exception:
            tokens = text.split()
        processed = [self.lemmatizer.lemmatize(t)
                     for t in tokens if t not in self.stop_words and len(t) > 2]
        return ' '.join(processed)


# ============================================================================
# EMOTION ANALYZER
# ============================================================================
class EnhancedEmotionAnalyzer:
    def __init__(self):
        self.ensemble_model = None
        self.vectorizer     = None
        self.label_encoder  = None
        self.preprocessor   = TextPreprocessor()
        self.stats          = {}
        self._models: dict  = {}

    def train(self, df: pd.DataFrame) -> dict:
        logger.info("Training started ...")
        df = df.copy()
        df['processed_text'] = df['text'].apply(self.preprocessor.preprocess)
        X = df['processed_text'].values
        y = df['emotion'].values

        self.label_encoder = LabelEncoder()
        y_enc = self.label_encoder.fit_transform(y)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y_enc, test_size=0.2, random_state=42, stratify=y_enc)

        self.vectorizer = TfidfVectorizer(
            max_features=20000, ngram_range=(1, 2),
            min_df=1, max_df=0.95, sublinear_tf=True)
        X_train_v = self.vectorizer.fit_transform(X_train)
        X_test_v  = self.vectorizer.transform(X_test)

        # Only 4 individual algorithms — no Ensemble in individual list
        algo_configs = {
            "Logistic Regression": LogisticRegression(
                C=100.0, max_iter=5000, solver='saga',
                class_weight='balanced', random_state=42,
                multi_class='multinomial', tol=1e-6),
            "Random Forest": RandomForestClassifier(
                n_estimators=100, max_depth=10,
                min_samples_split=10, min_samples_leaf=5,
                class_weight='balanced', random_state=42, n_jobs=-1),
            "SVM": SVC(
                kernel='rbf', C=1.0, gamma='scale',
                probability=True, class_weight='balanced', random_state=42),
            "Naive Bayes": MultinomialNB(alpha=3.0),
        }

        per_algo_accuracy:  dict = {}
        per_algo_per_class: dict = {}

        for name, clf in algo_configs.items():
            logger.info(f"  Training {name} ...")
            clf.fit(X_train_v, y_train)
            y_pred = clf.predict(X_test_v)
            acc    = accuracy_score(y_test, y_pred)
            per_algo_accuracy[name] = float(acc)

            cm = confusion_matrix(y_test, y_pred,
                                  labels=list(range(len(self.label_encoder.classes_))))
            class_acc = {}
            for idx, emo in enumerate(self.label_encoder.classes_):
                total   = int(cm[idx].sum())
                correct = int(cm[idx, idx])
                class_acc[emo] = float(correct / total) if total > 0 else 0.0
            per_algo_per_class[name] = class_acc
            self._models[name] = clf
            logger.info(f"    -> {acc:.2%}")

        # Ensemble trained for predictions but NOT added to accuracy dicts
        logger.info("  Training Ensemble (for predictions only) ...")
        self.ensemble_model = VotingClassifier(
            estimators=[
                ('lr',  algo_configs["Logistic Regression"]),
                ('rf',  algo_configs["Random Forest"]),
                ('svm', algo_configs["SVM"]),
            ],
            voting='soft', weights=[4, 1, 1])
        self.ensemble_model.fit(X_train_v, y_train)
        ens_pred = self.ensemble_model.predict(X_test_v)
        ens_acc  = accuracy_score(y_test, ens_pred)
        # ens_acc stored separately — NOT in per_algo_accuracy
        logger.info(f"  Ensemble -> {ens_acc:.2%} (used for predictions only)")

        self.stats = {
            "accuracy":           float(ens_acc),
            "per_algo_accuracy":  per_algo_accuracy,   # only LR, RF, SVM, NB
            "per_algo_per_class": per_algo_per_class,  # only LR, RF, SVM, NB
            "emotions":           self.label_encoder.classes_.tolist(),
            "trained_at":         datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "total_samples":      len(df),
            "train_samples":      len(X_train),
            "test_samples":       len(X_test),
            "model_type":         "Ensemble (LR x4 + RF + SVM) + NB",
        }
        logger.info(f"Done. LR={per_algo_accuracy.get('Logistic Regression',0):.2%}")
        return self.stats

    def predict(self, text: str) -> dict:
        if self.ensemble_model is None:
            raise ValueError("Model not trained yet!")
        processed = self.preprocessor.preprocess(text)
        vec       = self.vectorizer.transform([processed])

        ens_pred  = self.ensemble_model.predict(vec)[0]
        ens_proba = self.ensemble_model.predict_proba(vec)[0]
        emotion   = self.label_encoder.inverse_transform([ens_pred])[0]

        all_scores = {emo: float(ens_proba[i])
                      for i, emo in enumerate(self.label_encoder.classes_)}

        # per_algo_pred only for the 4 individual models
        per_algo_pred = {}
        for name, clf in self._models.items():
            pred  = clf.predict(vec)[0]
            proba = clf.predict_proba(vec)[0]
            per_algo_pred[name] = {
                "emotion":    self.label_encoder.inverse_transform([pred])[0],
                "confidence": float(max(proba)),
                "scores":     {emo: float(proba[i])
                               for i, emo in enumerate(self.label_encoder.classes_)},
            }

        return {
            "emotion":        emotion,
            "confidence":     float(max(ens_proba)),
            "all_scores":     all_scores,
            "per_algo_pred":  per_algo_pred,
            "processed_text": processed,
        }

    def save(self):
        with open(MODEL_PATH,      'wb') as f: pickle.dump(self.ensemble_model, f)
        with open(VECTORIZER_PATH, 'wb') as f: pickle.dump(self.vectorizer,     f)
        with open(ENCODER_PATH,    'wb') as f: pickle.dump(self.label_encoder,  f)
        with open(STATS_PATH,      'w')  as f: json.dump(self.stats, f, indent=2)
        ind = os.path.join(DATA_DIR, "individual_models.pkl")
        with open(ind, 'wb') as f: pickle.dump(self._models, f)

    def load(self) -> bool:
        if not os.path.exists(MODEL_PATH): return False
        with open(MODEL_PATH,      'rb') as f: self.ensemble_model = pickle.load(f)
        with open(VECTORIZER_PATH, 'rb') as f: self.vectorizer     = pickle.load(f)
        with open(ENCODER_PATH,    'rb') as f: self.label_encoder  = pickle.load(f)
        if os.path.exists(STATS_PATH):
            with open(STATS_PATH, 'r') as f: self.stats = json.load(f)
        ind = os.path.join(DATA_DIR, "individual_models.pkl")
        if os.path.exists(ind):
            with open(ind, 'rb') as f: self._models = pickle.load(f)
        return True


# ============================================================================
# FLASK APP
# ============================================================================
app = Flask(__name__)
CORS(app)
app.secret_key = 'sensitext-2024'
analyzer = EnhancedEmotionAnalyzer()

HTML_TEMPLATE = r'''
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>SensiText - Emotion Analyzer</title>
<link href="https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#0b0f1a;--surface:#111827;--surface2:#1c2333;--border:rgba(255,255,255,0.07);
  --text:#e8eaf0;--muted:#6b7280;--accent:#7c6bff;--accent2:#a78bfa;
}
body{font-family:'DM Sans',sans-serif;background:var(--bg);color:var(--text);min-height:100vh;line-height:1.6}
.wrapper{max-width:1140px;margin:0 auto;padding:40px 20px 80px}

header{text-align:center;margin-bottom:48px}
.logo{font-family:'Space Mono',monospace;font-size:clamp(2rem,5vw,3.2rem);font-weight:700;
  background:linear-gradient(135deg,#fff 0%,var(--accent2) 100%);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;letter-spacing:-1px}
.tagline{margin-top:8px;color:var(--muted);font-size:.95rem}
.badge{display:inline-flex;align-items:center;gap:6px;margin-top:12px;padding:6px 16px;
  background:rgba(124,107,255,.12);border:1px solid rgba(124,107,255,.35);border-radius:99px;
  font-size:.78rem;font-weight:700;color:var(--accent2);font-family:'Space Mono',monospace}

.card{background:var(--surface);border:1px solid var(--border);border-radius:20px;padding:28px;margin-bottom:24px}
.card-title{font-family:'Space Mono',monospace;font-size:.72rem;letter-spacing:2px;text-transform:uppercase;color:var(--muted);margin-bottom:16px}

textarea{width:100%;min-height:120px;padding:14px 16px;border-radius:12px;
  border:1.5px solid var(--border);background:var(--surface2);color:var(--text);
  font-family:'DM Sans',sans-serif;font-size:1rem;resize:vertical;transition:border-color .2s}
textarea:focus{outline:none;border-color:var(--accent)}
textarea::placeholder{color:var(--muted)}
.btn-row{display:flex;gap:10px;margin-top:12px}
.analyze-btn{flex:1;padding:14px;border-radius:12px;border:none;
  background:linear-gradient(135deg,var(--accent),#9f8bff);color:#fff;
  font-family:'Space Mono',monospace;font-size:.9rem;font-weight:700;letter-spacing:1px;
  cursor:pointer;transition:transform .15s,box-shadow .15s}
.analyze-btn:hover{transform:translateY(-2px);box-shadow:0 8px 24px rgba(124,107,255,.35)}
.analyze-btn:disabled{opacity:.5;cursor:not-allowed;transform:none}
.popup-btn{padding:14px 18px;border-radius:12px;border:1px solid var(--border);
  background:var(--surface2);color:var(--accent2);font-family:'Space Mono',monospace;
  font-size:.75rem;font-weight:700;cursor:pointer;transition:all .15s;white-space:nowrap}
.popup-btn:hover{border-color:var(--accent2);background:rgba(124,107,255,.1)}
.popup-btn:disabled{opacity:.4;cursor:not-allowed}

.spinner-wrap{display:flex;flex-direction:column;align-items:center;gap:12px;padding:32px;color:var(--muted)}
.spinner{width:32px;height:32px;border:3px solid rgba(124,107,255,.2);border-top-color:var(--accent);
  border-radius:50%;animation:spin .85s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}

.result-hero{text-align:center;padding:24px 16px 8px}
.hero-emoji{font-size:3.5rem;line-height:1}
.hero-emotion{font-family:'Space Mono',monospace;font-size:1.9rem;font-weight:700;
  text-transform:uppercase;letter-spacing:3px;margin:10px 0 4px}
.hero-conf{color:var(--muted);font-size:.9rem}
.sec-label{font-family:'Space Mono',monospace;font-size:.7rem;letter-spacing:2px;
  text-transform:uppercase;color:var(--muted);margin:20px 0 10px}

.emotion-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(130px,1fr));gap:10px}
.emo-tile{background:var(--surface2);border:1px solid var(--border);border-radius:14px;
  padding:12px 10px;text-align:center;transition:transform .15s}
.emo-tile.top{border-color:rgba(124,107,255,.55)}
.emo-tile:hover{transform:translateY(-2px)}
.emo-emoji{font-size:1.5rem;line-height:1}
.emo-name{font-size:.72rem;font-weight:600;text-transform:uppercase;letter-spacing:1px;margin:5px 0;color:var(--muted)}
.emo-bar{height:5px;background:rgba(255,255,255,.07);border-radius:99px;overflow:hidden;margin:5px 0}
.emo-fill{height:100%;border-radius:99px;transition:width .6s ease}
.emo-pct{font-family:'Space Mono',monospace;font-size:.82rem;font-weight:700}

.algo-pred-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:12px}
.algo-card{background:var(--surface2);border:1px solid var(--border);border-radius:14px;padding:14px;
  transition:transform .15s;position:relative}
.algo-card:hover{transform:translateY(-2px)}
.algo-card.best-algo{border-color:#FFD93D;box-shadow:0 0 0 1px #FFD93D22}
.best-badge{position:absolute;top:10px;right:10px;background:#FFD93D;color:#1a1f3a;
  font-family:'Space Mono',monospace;font-size:.6rem;font-weight:700;padding:2px 7px;
  border-radius:99px;letter-spacing:.5px}
.algo-name{font-family:'Space Mono',monospace;font-size:.68rem;font-weight:700;
  letter-spacing:1px;text-transform:uppercase;color:var(--muted);margin-bottom:8px}
.algo-pred-emotion{font-weight:700;font-size:.95rem;text-transform:capitalize;margin-bottom:2px}
.algo-pred-conf{font-size:.78rem;color:var(--muted);margin-bottom:8px}
.algo-acc-label{font-size:.68rem;color:var(--muted);margin-bottom:3px}
.algo-mini-bar{height:5px;background:rgba(255,255,255,.07);border-radius:99px;overflow:hidden}
.algo-mini-fill{height:100%;border-radius:99px;transition:width .6s ease}
.algo-mini-pct{font-family:'Space Mono',monospace;font-size:.75rem;font-weight:700;margin-top:3px}

.charts-2col{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-bottom:24px}
@media(max-width:720px){.charts-2col{grid-template-columns:1fr}}
.chart-box{background:var(--surface2);border:1px solid var(--border);border-radius:16px;padding:20px}
.chart-box-title{font-family:'Space Mono',monospace;font-size:.7rem;letter-spacing:2px;
  text-transform:uppercase;color:var(--muted);margin-bottom:14px}
.chart-wrap{position:relative;width:100%}

.stats-tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:10px;margin-bottom:20px}
.stat-tile{background:var(--surface2);border:1px solid var(--border);border-radius:14px;padding:14px}
.stat-name{font-size:.68rem;font-family:'Space Mono',monospace;text-transform:uppercase;
  letter-spacing:1px;color:var(--muted);margin-bottom:5px}
.stat-val{font-size:1.1rem;font-weight:700}
.stat-sub{font-family:'Space Mono',monospace;font-size:.72rem;color:var(--accent2);margin-top:2px}

.acc-row{display:flex;align-items:center;gap:10px;padding:9px 0;border-bottom:1px solid var(--border)}
.acc-row:last-child{border-bottom:none}
.acc-row.top-algo .acc-name{color:#FFD93D;font-weight:700}
.acc-name{font-size:.85rem;font-weight:600;min-width:158px;display:flex;align-items:center;gap:6px}
.acc-bar-wrap{flex:1}
.acc-bar{height:7px;background:rgba(255,255,255,.06);border-radius:99px;overflow:hidden}
.acc-fill{height:100%;border-radius:99px;transition:width .7s ease}
.acc-fill.top{background:linear-gradient(90deg,#FFD93D,#ffb700)}
.acc-fill.normal{background:linear-gradient(90deg,var(--accent),var(--accent2))}
.acc-pct{font-family:'Space Mono',monospace;font-size:.78rem;font-weight:700;min-width:46px;text-align:right}
.acc-pct.top{color:#FFD93D}
.acc-pct.normal{color:var(--accent2)}

.overlay{display:none;position:fixed;inset:0;background:rgba(0,0,0,.82);
  backdrop-filter:blur(8px);z-index:9999;align-items:center;justify-content:center;padding:20px}
.overlay.open{display:flex}
.popup{background:var(--surface);border:1px solid var(--border);border-radius:24px;
  width:100%;max-width:960px;max-height:90vh;overflow-y:auto;padding:32px;position:relative;
  animation:popIn .28s ease}
@keyframes popIn{from{opacity:0;transform:scale(.93)}to{opacity:1;transform:scale(1)}}
.popup-close{position:absolute;top:18px;right:18px;width:34px;height:34px;border-radius:50%;
  background:var(--surface2);border:1px solid var(--border);color:var(--muted);
  font-size:1rem;cursor:pointer;display:flex;align-items:center;justify-content:center;transition:all .15s}
.popup-close:hover{background:rgba(255,80,80,.15);color:#FF6B6B;border-color:#FF6B6B}
.popup-title{font-family:'Space Mono',monospace;font-size:1rem;font-weight:700;margin-bottom:24px;color:var(--accent2)}
.popup-2col{display:grid;grid-template-columns:1fr 1fr;gap:20px}
@media(max-width:620px){.popup-2col{grid-template-columns:1fr}}

.fade-in{animation:fadeUp .4s ease both}
@keyframes fadeUp{from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:translateY(0)}}
@media(max-width:600px){
  .card{padding:18px}
  .emotion-grid,.algo-pred-grid,.stats-tiles{grid-template-columns:repeat(2,1fr)}
  .btn-row{flex-direction:column}
}
</style>
</head>
<body>
<div class="wrapper">

<header>
  <div class="logo">SensiText</div>
  <div class="tagline">Advanced Textual Emotion Recognition</div>
  <div class="badge">&#9889; LR · RF · SVM · NB &nbsp;|&nbsp; 900 Samples</div>
</header>

<div class="card">
  <div class="card-title">Enter Your Text</div>
  <textarea id="textInput" placeholder="Type anything... e.g. I just got promoted and I am over the moon!"></textarea>
  <div class="btn-row">
    <button class="analyze-btn" id="analyzeBtn" onclick="analyzeEmotion()">Analyze Emotion</button>
    <button class="popup-btn"   id="popupBtn"   onclick="openPopup()" disabled>&#128202; View Graphs</button>
  </div>
</div>

<div id="predictionSection" style="display:none">
  <div class="card fade-in" id="heroCard"></div>

  <!-- Inline charts: emotion scores + algo accuracy (NO Ensemble) -->
  <div class="charts-2col fade-in" id="inlineRow1" style="display:none">
    <div class="chart-box">
      <div class="chart-box-title">Emotion Score Breakdown</div>
      <div class="chart-wrap" style="height:240px"><canvas id="c_emotion"></canvas></div>
    </div>
    <div class="chart-box">
      <div class="chart-box-title">Algorithm Accuracy Comparison</div>
      <div class="chart-wrap" style="height:240px"><canvas id="c_algoAcc"></canvas></div>
    </div>
  </div>

  <div class="card fade-in" id="algoCard">
    <div class="card-title">Per-Algorithm Prediction</div>
    <div class="algo-pred-grid" id="algoGrid"></div>
  </div>
</div>

<!-- Model stats (NO Ensemble in accuracy list) -->
<div class="card" id="statsSection" style="display:none">
  <div class="card-title">Model Performance</div>
  <div class="stats-tiles" id="statsGrid"></div>
  <div class="card-title" style="margin-top:4px">Algorithm Accuracy (sorted)</div>
  <div id="algoAccList"></div>
</div>

</div>

<!-- POPUP (NO Ensemble in any chart) -->
<div class="overlay" id="overlay" onclick="closePopupOutside(event)">
  <div class="popup">
    <button class="popup-close" onclick="closePopup()">&#10005;</button>
    <div class="popup-title">&#128202; Graph Dashboard</div>
    <div class="popup-2col">
      <div class="chart-box">
        <div class="chart-box-title">Emotion Score Breakdown</div>
        <div class="chart-wrap" style="height:260px"><canvas id="p_emotion"></canvas></div>
      </div>
      <div class="chart-box">
        <div class="chart-box-title">Algorithm Accuracy Comparison</div>
        <div class="chart-wrap" style="height:260px"><canvas id="p_algoAcc"></canvas></div>
      </div>
    </div>

  </div>
</div>

<script>
const COLORS = {joy:"#FFD93D",sadness:"#6C9BD1",anger:"#FF6B6B",fear:"#9B59B6",love:"#FF69B4",surprise:"#00D9FF"};
const EMOJIS = {joy:"😊",sadness:"😢",anger:"😠",fear:"😨",love:"❤️",surprise:"😲"};

// Only 4 individual algos — Ensemble excluded everywhere in UI
const ALGO_ORDER = ["Logistic Regression","Random Forest","SVM","Naive Bayes"];
const ALGO_COLORS_MAP = {
  "Logistic Regression":"#7c6bff",
  "Random Forest":"#00D9FF",
  "SVM":"#FF69B4",
  "Naive Bayes":"#FFD93D"
};

let lastResult = null, lastStats = null;
const cRefs = {};

function getTopAlgo(pa){ return Object.entries(pa).reduce((a,b)=>b[1]>a[1]?b:a,['',0])[0]; }

window.addEventListener('DOMContentLoaded', fetchStats);

async function fetchStats(){
  try{
    const d = await (await fetch('/api/stats')).json();
    if(d.success && d.stats && d.stats.per_algo_accuracy){
      lastStats = d.stats; renderStats(d.stats);
    }
  }catch(e){}
}

function renderStats(stats){
  document.getElementById('statsSection').style.display = 'block';
  const pa  = stats.per_algo_accuracy || {};
  const top = getTopAlgo(pa);

  document.getElementById('statsGrid').innerHTML = `
    <div class="stat-tile">
      <div class="stat-name">Best Algorithm</div>
      <div class="stat-val" style="color:#FFD93D;font-size:.9rem">${top}</div>
      <div class="stat-sub">${(pa[top]*100).toFixed(1)}% accuracy</div>
    </div>
    <div class="stat-tile">
      <div class="stat-name">Train / Test</div>
      <div class="stat-val">${stats.train_samples} / ${stats.test_samples}</div>
      <div class="stat-sub">${stats.total_samples} total samples</div>
    </div>
    <div class="stat-tile">
      <div class="stat-name">Emotions</div>
      <div class="stat-val">${(stats.emotions||[]).length}</div>
      <div class="stat-sub">${(stats.emotions||[]).join(', ')}</div>
    </div>
    <div class="stat-tile">
      <div class="stat-name">Trained At</div>
      <div class="stat-val" style="font-size:.78rem">${stats.trained_at||'N/A'}</div>
      <div class="stat-sub">${stats.model_type||''}</div>
    </div>`;

  // Accuracy list — only ALGO_ORDER (no Ensemble)
  document.getElementById('algoAccList').innerHTML =
    ALGO_ORDER.filter(a => pa[a] !== undefined)
      .sort((a,b) => pa[b]-pa[a])
      .map(a => {
        const pct   = (pa[a]*100).toFixed(1);
        const isTop = a === top;
        return `<div class="acc-row${isTop?' top-algo':''}">
          <div class="acc-name">${isTop?'<span>&#128081;</span>':''}${a}</div>
          <div class="acc-bar-wrap">
            <div class="acc-bar">
              <div class="acc-fill ${isTop?'top':'normal'}" style="width:${pct}%"></div>
            </div>
          </div>
          <div class="acc-pct ${isTop?'top':'normal'}">${pct}%</div>
        </div>`;
      }).join('');
}

async function analyzeEmotion(){
  const text = document.getElementById('textInput').value.trim();
  if(!text){alert('Please enter some text!');return;}
  const btn=document.getElementById('analyzeBtn'), popBtn=document.getElementById('popupBtn');
  btn.disabled=popBtn.disabled=true; btn.textContent='Analyzing...';
  document.getElementById('predictionSection').style.display='block';
  document.getElementById('heroCard').innerHTML='<div class="spinner-wrap"><div class="spinner"></div><p>Analyzing...</p></div>';
  document.getElementById('algoCard').innerHTML='<div class="card-title">Per-Algorithm Prediction</div><div class="spinner-wrap"><div class="spinner"></div></div>';
  document.getElementById('inlineRow1').style.display='none';
  try{
    const data = await (await fetch('/api/predict',{method:'POST',
      headers:{'Content-Type':'application/json'},body:JSON.stringify({text})})).json();
    if(data.success){
      lastResult=data.result; renderPrediction(data.result);
      if(!lastStats) await fetchStats();
      renderInlineCharts(data.result, lastStats);
      popBtn.disabled=false;
    }else{
      document.getElementById('heroCard').innerHTML=
        `<div class="spinner-wrap"><p style="color:#FF6B6B">Error: ${data.message}</p></div>`;
    }
  }catch(e){
    document.getElementById('heroCard').innerHTML=
      '<div class="spinner-wrap"><p style="color:#FF6B6B">Network error.</p></div>';
  }
  btn.disabled=false; btn.textContent='Analyze Emotion';
}

function renderPrediction(result){
  const {emotion,confidence,all_scores,per_algo_pred}=result;
  const color=COLORS[emotion]||'#fff';
  const sorted=Object.entries(all_scores).sort((a,b)=>b[1]-a[1]);

  const tiles=sorted.map(([emo,score])=>{
    const pct=(score*100).toFixed(1);
    return `<div class="emo-tile${emo===emotion?' top':''}">
      <div class="emo-emoji">${EMOJIS[emo]||''}</div>
      <div class="emo-name">${emo}</div>
      <div class="emo-bar"><div class="emo-fill" style="width:${pct}%;background:${COLORS[emo]||'#aaa'}"></div></div>
      <div class="emo-pct" style="color:${COLORS[emo]||'#fff'}">${pct}%</div>
    </div>`;
  }).join('');

  document.getElementById('heroCard').innerHTML=`
    <div class="result-hero">
      <div class="hero-emoji">${EMOJIS[emotion]||''}</div>
      <div class="hero-emotion" style="color:${color}">${emotion}</div>
      <div class="hero-conf">${(confidence*100).toFixed(1)}% confidence (Ensemble)</div>
    </div>
    <div class="sec-label">Emotion Score Breakdown</div>
    <div class="emotion-grid">${tiles}</div>`;

  const pa      = (lastStats&&lastStats.per_algo_accuracy)||{};
  const topAlgo = lastStats?getTopAlgo(pa):'';

  // Only show 4 individual algo cards — no Ensemble card
  const algoCards = ALGO_ORDER
    .filter(name => per_algo_pred[name])
    .map(name => {
      const ap    = per_algo_pred[name];
      const col   = COLORS[ap.emotion]||'#fff';
      const apct  = (ap.confidence*100).toFixed(1);
      const isTop = name===topAlgo;
      const accVal= pa[name]!==undefined?(pa[name]*100).toFixed(1):null;
      return `<div class="algo-card${isTop?' best-algo':''}">
        ${isTop?'<div class="best-badge">&#128081; TOP</div>':''}
        <div class="algo-name">${name}</div>
        <div class="algo-pred-emotion" style="color:${col}">${EMOJIS[ap.emotion]||''} ${ap.emotion}</div>
        <div class="algo-pred-conf">${apct}% confidence</div>
        <div class="algo-acc-label">Test Accuracy</div>
        <div class="algo-mini-bar">
          <div class="algo-mini-fill" style="width:${accVal||0}%;background:${isTop?'#FFD93D':ALGO_COLORS_MAP[name]||'#7c6bff'}"></div>
        </div>
        <div class="algo-mini-pct" style="color:${isTop?'#FFD93D':'var(--accent2)'}">
          ${accVal?accVal+'%':'-'}
        </div>
      </div>`;
    }).join('');

  document.getElementById('algoCard').innerHTML=
    `<div class="card-title">Per-Algorithm Prediction</div><div class="algo-pred-grid">${algoCards}</div>`;
}

function destroyChart(id){if(cRefs[id]){cRefs[id].destroy();delete cRefs[id];}}

const baseOpts={
  responsive:true,maintainAspectRatio:false,
  plugins:{legend:{display:false},tooltip:{callbacks:{label:c=>`${c.parsed.y.toFixed(1)}%`}}},
  scales:{
    x:{ticks:{color:'#9ca3af',font:{family:'DM Sans',size:10}},grid:{color:'rgba(255,255,255,.04)'}},
    y:{beginAtZero:true,max:100,
       ticks:{color:'#9ca3af',font:{family:'Space Mono',size:10},callback:v=>v+'%'},
       grid:{color:'rgba(255,255,255,.04)'}}
  }
};

function buildEmotionChart(id, scores){
  destroyChart(id);
  const sorted=Object.entries(scores).sort((a,b)=>b[1]-a[1]);
  cRefs[id]=new Chart(document.getElementById(id).getContext('2d'),{
    type:'bar',
    data:{
      labels:sorted.map(([e])=>e.charAt(0).toUpperCase()+e.slice(1)),
      datasets:[{label:'Score %',
        data:sorted.map(([,v])=>parseFloat((v*100).toFixed(1))),
        backgroundColor:sorted.map(([e])=>COLORS[e]||'#aaa'),
        borderRadius:8,borderSkipped:false}]
    },
    options:baseOpts
  });
}

function buildAlgoAccChart(id, stats){
  destroyChart(id);
  const pa  = stats.per_algo_accuracy||{};
  const top = getTopAlgo(pa);
  // Only ALGO_ORDER — Ensemble excluded
  const algos = ALGO_ORDER.filter(a=>pa[a]!==undefined);
  cRefs[id]=new Chart(document.getElementById(id).getContext('2d'),{
    type:'bar',
    data:{
      labels:algos,
      datasets:[{label:'Accuracy %',
        data:algos.map(a=>parseFloat((pa[a]*100).toFixed(1))),
        backgroundColor:algos.map(a=>a===top?'#FFD93D':ALGO_COLORS_MAP[a]||'#7c6bff'),
        borderRadius:8,borderSkipped:false}]
    },
    options:{...baseOpts,
      scales:{...baseOpts.scales,
        x:{...baseOpts.scales.x,ticks:{...baseOpts.scales.x.ticks,maxRotation:15}}}}
  });
}

function renderInlineCharts(result, stats){
  if(!result||!stats)return;
  document.getElementById('inlineRow1').style.display='grid';
  setTimeout(()=>{
    buildEmotionChart('c_emotion', result.all_scores);
    buildAlgoAccChart('c_algoAcc', stats);
  },80);
}

function openPopup(){
  if(!lastResult||!lastStats)return;
  document.getElementById('overlay').classList.add('open');
  document.body.style.overflow='hidden';
  setTimeout(()=>{
    buildEmotionChart('p_emotion', lastResult.all_scores);
    buildAlgoAccChart('p_algoAcc', lastStats);
  },80);
}

function closePopup(){
  document.getElementById('overlay').classList.remove('open');
  document.body.style.overflow='';
  ['p_emotion','p_algoAcc'].forEach(id=>destroyChart(id));
}

function closePopupOutside(e){if(e.target.id==='overlay')closePopup();}
document.addEventListener('keydown',e=>{if(e.key==='Escape')closePopup();});
document.addEventListener('DOMContentLoaded',()=>{
  document.getElementById('textInput').addEventListener('keydown',e=>{
    if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();analyzeEmotion();}
  });
});
</script>
</body>
</html>
'''

@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(force=True) or {}
        text = data.get('text','').strip()
        if not text:
            return jsonify({'success':False,'message':'Text is required'}), 400
        return jsonify({'success':True,'result':analyzer.predict(text)})
    except Exception as e:
        logger.error(f"Predict error: {e}")
        return jsonify({'success':False,'message':str(e)}), 500

@app.route('/api/train', methods=['POST'])
def train_route():
    try:
        df    = create_enhanced_dataset()
        stats = analyzer.train(df)
        analyzer.save()
        return jsonify({'success':True,'message':'Model trained!','stats':stats})
    except Exception as e:
        return jsonify({'success':False,'message':str(e)}), 500

@app.route('/api/stats', methods=['GET'])
def get_stats():
    return jsonify({'success':True,'stats':analyzer.stats})

if __name__ == '__main__':
    for f in [MODEL_PATH, VECTORIZER_PATH, ENCODER_PATH, STATS_PATH,
              os.path.join(DATA_DIR, "individual_models.pkl")]:
        if os.path.exists(f): os.remove(f)

    logger.info("Training ...")
    df = create_enhanced_dataset()
    analyzer.train(df)
    analyzer.save()

    pa  = analyzer.stats.get('per_algo_accuracy', {})
    top = max(pa, key=pa.get) if pa else 'N/A'

    print("\n" + "="*65)
    print("  SensiText — Emotion Recognition System")
    print("="*65)
    print(f"  Samples : {analyzer.stats.get('total_samples',0)} (150 per emotion)")
    print(f"\n  Per-Algorithm Accuracy (Ensemble excluded from display):")
    for algo, acc in sorted(pa.items(), key=lambda x: -x[1]):
        crown = " <<< TOP" if algo==top else ""
        bar   = "#"*int(acc*30)
        print(f"    {algo:<22} {acc:.2%}  {bar}{crown}")
    print(f"\n  Server : http://localhost:5000")
    print("="*65+"\n")

    app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False)
