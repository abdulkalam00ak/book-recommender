"""Category, learning-goal, and novel-emotion discovery engine powered by live Open Library + SQLite."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from book_database import BookDatabase
from live_book_api import LiveBookAPI, normalize_language_code
from recommender import _bayesian_rating, _fold_title, _is_study_guide_or_summary, _popularity_score

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DiscoveryProfile:
    key: str
    kind: str  # "category" | "emotion"
    label: str
    icon: str
    tagline: str
    help_text: str
    keywords: Tuple[str, ...]
    live_queries: Tuple[Tuple[str, Optional[str]], ...]
    landmark_titles: Tuple[str, ...] = field(default_factory=tuple)
    accent_bg: str = "#EFF6FF"
    accent_fg: str = "#1D4ED8"
    accent_border: str = "#BFDBFE"
    intensity_label: str = ""


# Target languages supported inside the "Learn a Language" helper
LEARN_LANGUAGE_OPTIONS: Dict[str, Dict[str, Any]] = {
    "eng": {
        "label": "English",
        "live_queries": (
            ("Word Power Made Easy Norman Lewis", "eng"),
            ("English Grammar in Use Raymond Murphy", "eng"),
            ("Spoken English conversation guide", "eng"),
        ),
        "keywords": ("english grammar", "vocabulary", "word power", "spoken english", "english language", "fluent english", "elements of style"),
        "landmarks": ("word power made easy", "english grammar in use", "the elements of style", "high school english grammar"),
    },
    "hin": {
        "label": "Hindi (हिन्दी)",
        "live_queries": (
            ("Learn Hindi Rupert Snell", "eng"),
            ("Colloquial Hindi Tej Bhatia", "eng"),
            ("Hindi grammar textbook beginners", "eng"),
        ),
        "keywords": ("learn hindi", "complete hindi", "colloquial hindi", "hindi grammar", "hindi reader", "teach yourself hindi", "hindi for beginners", "devanagari"),
        "landmarks": ("complete hindi", "teach yourself hindi", "colloquial hindi", "hindi: an essential grammar", "elementary hindi"),
    },
    "jpn": {
        "label": "Japanese (日本語)",
        "live_queries": (
            ("Genki Japanese textbook", "eng"),
            ("Remembering the Kanji Heisig", "eng"),
            ("Japanese from Zero", "eng"),
        ),
        "keywords": ("genki", "kanji", "hiragana", "katakana", "japanese grammar", "japanese language", "japanese from zero", "minna no nihongo", "learn japanese"),
        "landmarks": ("genki", "remembering the kanji", "japanese from zero", "a dictionary of basic japanese grammar", "tae kim"),
    },
    "fra": {
        "label": "French (Français)",
        "live_queries": (
            ("Fluent Forever Gabriel Wyner", "eng"),
            ("Practice Makes Perfect French", "eng"),
            ("Easy French Step-by-Step", "eng"),
        ),
        "keywords": ("french grammar", "learn french", "complete french", "easy french", "french step-by-step", "colloquial french", "french vocabulary"),
        "landmarks": ("easy french step-by-step", "practice makes perfect: complete french grammar", "fluent forever"),
    },
    "spa": {
        "label": "Spanish (Español)",
        "live_queries": (
            ("Easy Spanish Step-by-Step", "eng"),
            ("Madrigal's Magic Key to Spanish", "eng"),
            ("Practice Makes Perfect Spanish", "eng"),
        ),
        "keywords": ("spanish grammar", "learn spanish", "magic key to spanish", "easy spanish", "complete spanish", "spanish vocabulary"),
        "landmarks": ("madrigal's magic key to spanish", "easy spanish step-by-step", "practice makes perfect: complete spanish grammar"),
    },
    "deu": {
        "label": "German (Deutsch)",
        "live_queries": (
            ("Learn German beginners grammar", "eng"),
            ("Practice Makes Perfect German", "eng"),
            ("Short Stories in German Olly Richards", "eng"),
        ),
        "keywords": ("german grammar", "learn german", "complete german", "short stories in german", "colloquial german", "german for beginners"),
        "landmarks": ("short stories in german for beginners", "practice makes perfect: complete german grammar"),
    },
    "san": {
        "label": "Sanskrit (संस्कृत)",
        "live_queries": (
            ("Sanskrit grammar beginners", "eng"),
            ("Teach Yourself Sanskrit", "eng"),
            ("Learn Sanskrit", "eng"),
        ),
        "keywords": ("sanskrit grammar", "learn sanskrit", "teach yourself sanskrit", "introduction to sanskrit", "sanskrit language", "devanagari"),
        "landmarks": ("introduction to sanskrit", "complete sanskrit", "devavanipravesika"),
    },
    "kor": {
        "label": "Korean (한국어)",
        "live_queries": (
            ("Talk To Me In Korean", "eng"),
            ("Korean grammar in use", "eng"),
            ("Learn Korean beginners", "eng"),
        ),
        "keywords": ("korean grammar", "learn korean", "talk to me in korean", "hangul", "korean language", "korean made simple"),
        "landmarks": ("talk to me in korean", "korean grammar in use", "korean made simple"),
    },
    "ara": {
        "label": "Arabic (العربية)",
        "live_queries": (
            ("Arabic for beginners textbook", "eng"),
            ("Al-Kitaab Arabic", "eng"),
            ("Mastering Arabic", "eng"),
        ),
        "keywords": ("learn arabic", "mastering arabic", "arabic grammar", "al-kitaab", "arabic language", "arabic for beginners"),
        "landmarks": ("mastering arabic", "al-kitaab", "easy arabic grammar"),
    },
    "any": {
        "label": "How to Learn ANY Language",
        "live_queries": (
            ("Fluent Forever Gabriel Wyner", "eng"),
            ("Fluent in 3 Months Benny Lewis", "eng"),
            ("Short Stories in Spanish Olly Richards", "eng"),
        ),
        "keywords": ("fluent forever", "fluent in 3 months", "language learning", "polyglot", "second language", "linguistics", "learn a language", "grammar", "vocabulary", "short stories in"),
        "landmarks": ("fluent forever", "fluent in 3 months", "word power made easy", "ultralearning", "complete hindi", "genki"),
    },
}


# ---------- Category & Goal Profiles ----------
CATEGORY_PROFILES: Dict[str, DiscoveryProfile] = {
    "learn_language": DiscoveryProfile(
        key="learn_language",
        kind="category",
        label="Learn a Language",
        icon="🗣️",
        tagline="Grammar, vocabulary, speaking & immersion books that actually teach a language.",
        help_text="Pick a target language below to find the most helpful textbooks, word-builders, and beginner readers.",
        keywords=(
            "language learning", "learn", "grammar", "vocabulary", "dictionary",
            "fluency", "fluent", "polyglot", "textbook", "conversation",
            "word power", "spoken", "kanji", "devanagari", "colloquial", "linguistics",
        ),
        live_queries=(
            ("Fluent Forever Gabriel Wyner", "eng"),
            ("Word Power Made Easy Norman Lewis", "eng"),
            ("Complete Hindi Rupert Snell", "eng"),
        ),
        landmark_titles=(
            "fluent forever", "word power made easy", "fluent in 3 months",
            "complete hindi", "english grammar in use", "genki",
            "madrigal's magic key to spanish", "easy french step-by-step",
        ),
        accent_bg="#E4F5FF",
        accent_fg="#00479B",
        accent_border="#7AC3ED",
        intensity_label="Language Mastery",
    ),
    "build_habits": DiscoveryProfile(
        key="build_habits",
        kind="category",
        label="Build Habits & Discipline",
        icon="🔁",
        tagline="Science-backed books to build good habits, break bad ones & stay consistent.",
        help_text="Best for readers wanting practical systems, daily routines, focus, and willpower.",
        keywords=(
            "habit", "habits", "atomic habits", "discipline", "routine", "productivity",
            "self-help", "focus", "deep work", "willpower", "consistency", "procrastination",
            "personal development", "time management", "mindset", "motivation", "behavior",
        ),
        live_queries=(
            ("Atomic Habits James Clear", "eng"),
            ("The Power of Habit Charles Duhigg", "eng"),
            ("Tiny Habits BJ Fogg", "eng"),
            ("Deep Work Cal Newport", "eng"),
        ),
        landmark_titles=(
            "atomic habits", "the power of habit", "tiny habits", "deep work",
            "the 7 habits of highly effective people", "make time", "essentialism",
            "indistractable", "can't hurt me", "the compound effect", "grit",
            "the subtle art of not giving a f*ck", "eat that frog",
        ),
        accent_bg="#FFF6DB",
        accent_fg="#7A5E06",
        accent_border="#F4D46F",
        intensity_label="Habit Building",
    ),
    "finance_money": DiscoveryProfile(
        key="finance_money",
        kind="category",
        label="Money, Finance & Investing",
        icon="💰",
        tagline="Understand wealth psychology, budgeting, compounding, and smart investing.",
        help_text="Actionable personal finance and investing classics for beginners through pros.",
        keywords=(
            "finance", "investing", "investment", "money", "wealth", "rich",
            "stock", "economics", "budget", "financial", "capital", "millionaire",
        ),
        live_queries=(
            ("The Psychology of Money Morgan Housel", "eng"),
            ("Rich Dad Poor Dad Robert Kiyosaki", "eng"),
            ("The Intelligent Investor Benjamin Graham", "eng"),
        ),
        landmark_titles=(
            "the psychology of money", "rich dad poor dad", "the intelligent investor",
            "the richest man in babylon", "i will teach you to be rich", "your money or your life",
            "let's talk money",
        ),
        accent_bg="#E9F3CE",
        accent_fg="#3F5604",
        accent_border="#C6DD88",
        intensity_label="Financial Literacy",
    ),
    "mental_health": DiscoveryProfile(
        key="mental_health",
        kind="category",
        label="Mental Health & Mindfulness",
        icon="🧘",
        tagline="Ease stress, understand emotions, sleep better, and find inner calm.",
        help_text="Grounded psychology, therapy insights, anxiety relief, and mindfulness guides.",
        keywords=(
            "mental health", "anxiety", "stress", "mindfulness", "meditation", "calm",
            "therapy", "psychology", "sleep", "healing", "trauma", "happiness", "peace",
            "well-being", "emotional intelligence", "depression", "grief", "self-care",
        ),
        live_queries=(
            ("The Power of Now Eckhart Tolle", "eng"),
            ("Feeling Good David Burns", "eng"),
            ("Why We Sleep Matthew Walker", "eng"),
            ("Ikigai Hector Garcia", "eng"),
        ),
        landmark_titles=(
            "the power of now", "feeling good", "why we sleep", "ikigai",
            "maybe you should talk to someone", "the body keeps the score",
            "stolen focus", "emotional intelligence", "the happiness trap",
        ),
        accent_bg="#E9F3CE",
        accent_fg="#4F8111",
        accent_border="#C6DD88",
        intensity_label="Calm & Wellbeing",
    ),
    "communication": DiscoveryProfile(
        key="communication",
        kind="category",
        label="Communication & People Skills",
        icon="🤝",
        tagline="Speak clearly, persuade ethically, negotiate better & build strong relationships.",
        help_text="Essential reads for social confidence, leadership, and meaningful conversations.",
        keywords=(
            "communication", "influence", "friends", "negotiation", "persuasion",
            "speaking", "charisma", "conversation", "leadership", "relationships",
            "empathy", "listening", "body language", "social skills",
        ),
        live_queries=(
            ("How to Win Friends and Influence People", "eng"),
            ("Never Split the Difference Chris Voss", "eng"),
            ("Crucial Conversations", "eng"),
        ),
        landmark_titles=(
            "how to win friends and influence people", "never split the difference",
            "crucial conversations", "talk like ted", "quiet", "nonviolent communication",
            "influence", "supercommunicators",
        ),
        accent_bg="#EDDEFF",
        accent_fg="#4D0C98",
        accent_border="#CCA7F7",
        intensity_label="Social Mastery",
    ),
    "career_business": DiscoveryProfile(
        key="career_business",
        kind="category",
        label="Business, Career & Strategy",
        icon="💼",
        tagline="Build startups, sharpen strategy, make wiser decisions & grow your career.",
        help_text="Founder memoirs, management playbooks, and modern strategic thinking.",
        keywords=(
            "business", "startup", "entrepreneur", "strategy", "management",
            "leadership", "career", "innovation", "marketing", "decision", "economics",
        ),
        live_queries=(
            ("Zero to One Peter Thiel", "eng"),
            ("The Lean Startup Eric Ries", "eng"),
            ("Good to Great Jim Collins", "eng"),
        ),
        landmark_titles=(
            "zero to one", "the lean startup", "good to great", "start with why",
            "thinking, fast and slow", "the hard thing about hard things", "shoe dog",
            "so good they can't ignore you",
        ),
        accent_bg="#F1F5F9",
        accent_fg="#334155",
        accent_border="#CBD5E1",
        intensity_label="Career Growth",
    ),
    "coding_tech": DiscoveryProfile(
        key="coding_tech",
        kind="category",
        label="Coding, AI & Tech Skills",
        icon="💻",
        tagline="Learn programming, software architecture, algorithms, and AI fundamentals.",
        help_text="Practical technical books trusted by engineers and self-taught learners.",
        keywords=(
            "programming", "python", "coding", "software", "computer science",
            "algorithms", "machine learning", "artificial intelligence", "data",
            "clean code", "architecture", "system design", "javascript",
        ),
        live_queries=(
            ("Clean Code Robert Martin", "eng"),
            ("Python Crash Course Eric Matthes", "eng"),
            ("Designing Data-Intensive Applications", "eng"),
        ),
        landmark_titles=(
            "clean code", "python crash course", "designing data-intensive applications",
            "the pragmatic programmer", "automate the boring stuff with python",
            "grokking algorithms", "hands-on machine learning",
        ),
        accent_bg="#E4F5FF",
        accent_fg="#0064C3",
        accent_border="#7AC3ED",
        intensity_label="Tech Mastery",
    ),
    "philosophy_wisdom": DiscoveryProfile(
        key="philosophy_wisdom",
        kind="category",
        label="Philosophy & Life Wisdom",
        icon="🧭",
        tagline="Timeless Stoic, Indian, and global wisdom for clarity, courage, and meaning.",
        help_text="Deep thinkers across cultures — from Marcus Aurelius to the Bhagavad Gita.",
        keywords=(
            "philosophy", "stoic", "stoicism", "wisdom", "meaning", "ethics",
            "meditations", "gita", "vedanta", "buddhism", "zen", "tao", "existential",
            "spirituality", "epictetus", "seneca", "life",
        ),
        live_queries=(
            ("Meditations Marcus Aurelius", "eng"),
            ("Man's Search for Meaning Viktor Frankl", "eng"),
            ("Bhagavad Gita", "eng"),
        ),
        landmark_titles=(
            "meditations", "man's search for meaning", "bhagavad gita", "tao te ching",
            "letters from a stoic", "the obstacle is the way", "siddhartha",
            "the art of living", "zen and the art of motorcycle maintenance",
        ),
        accent_bg="#EDDEFF",
        accent_fg="#4D0C98",
        accent_border="#CCA7F7",
        intensity_label="Timeless Wisdom",
    ),
    "science_history": DiscoveryProfile(
        key="science_history",
        kind="category",
        label="Science, Space & History",
        icon="🔬",
        tagline="Expand your worldview with big-idea science, cosmos, and human history.",
        help_text="Accessible, eye-opening non-fiction that turns complex topics into page-turners.",
        keywords=(
            "science", "history", "physics", "cosmos", "astronomy", "evolution",
            "biology", "civilization", "empire", "world war", "india--history", "sapiens",
            "anthropology", "universe", "biography", "historical",
        ),
        live_queries=(
            ("Sapiens Yuval Noah Harari", "eng"),
            ("A Brief History of Time Stephen Hawking", "eng"),
            ("The Discovery of India Nehru", "eng"),
        ),
        landmark_titles=(
            "sapiens", "a brief history of time", "cosmos", "astrophysics for people in a hurry",
            "a short history of nearly everything", "the discovery of india", "india after gandhi",
            "guns, germs, and steel", "the selfish gene",
        ),
        accent_bg="#FFEFE3",
        accent_fg="#F25B0E",
        accent_border="#F7D1B6",
        intensity_label="Big Ideas",
    ),
    "hindi_classics": DiscoveryProfile(
        key="hindi_classics",
        kind="category",
        label="Hindi Sahitya & Novels",
        icon="🪔",
        tagline="Celebrate Hindi fiction, poetry, satire, and iconic Indian storytellers.",
        help_text="From Premchand and Dharmavir Bharati to modern voices like Divya Prakash Dubey.",
        keywords=(
            "hindi", "हिन्दी", "उपन्यास", "कविता", "कहानी", "साहित्य", "premchand",
            "bharati", "sahni", "shukla", "bachchan", "renu", "verma", "kaul", "dubey",
            "madhushala", "godan", "raag darbari", "tamas",
        ),
        live_queries=(
            ("Premchand", "hin"),
            ("गुनाहों का देवता", "hin"),
            ("Harivansh Rai Bachchan", "hin"),
            ("Manav Kaul", "hin"),
        ),
        landmark_titles=(
            "godan", "godaan", "gaban", "nirmala", "गुनाहों का देवता", "तमस",
            "raag darbari", "madhushala", "madhuśālā", "kamayani", "october junction",
            "maila anchal", "kafan", "mansarovar",
        ),
        accent_bg="#FFF6DB",
        accent_fg="#C2970D",
        accent_border="#F4D46F",
        intensity_label="Hindi Classics",
    ),
}


# ---------- Novel Emotion & Feeling Profiles ----------
EMOTION_PROFILES: Dict[str, DiscoveryProfile] = {
    "heartbreak": DiscoveryProfile(
        key="heartbreak",
        kind="emotion",
        label="Heartbreaking & Tearjerker",
        icon="💔",
        tagline="Novels that will ache, move you deeply, and possibly break your heart.",
        help_text="Grief, sacrifice, doomed love, bittersweet goodbyes, and unforgettable endings.",
        keywords=(
            "tragedy", "tragic", "grief", "loss", "heartbreak", "bereavement",
            "sad", "tearjerker", "bittersweet", "death", "war", "separation",
            "sacrifice", "pain", "sorrow", "emotional", "family drama", "devastating",
            "love", "melancholy", "longing", "regret", "farewell", "दुख", "वियोग", "दर्द",
        ),
        live_queries=(
            ("The Kite Runner Khaled Hosseini", "eng"),
            ("A Thousand Splendid Suns", "eng"),
            ("The Book Thief Markus Zusak", "eng"),
            ("A Little Life Hanya Yanagihara", "eng"),
            ("The Fault in Our Stars", "eng"),
            ("गुनाहों का देवता", "hin"),
        ),
        landmark_titles=(
            "the kite runner", "a thousand splendid suns", "the book thief",
            "a little life", "the fault in our stars", "the song of achilles",
            "me before you", "never let me go", "norwegian wood",
            "गुनाहों का देवता", "godan", "devdas", "the god of small things",
            "pachinko", "flowers for algernon", "a fine balance",
        ),
        accent_bg="#FFEAEF",
        accent_fg="#CD5786",
        accent_border="#FFD0DC",
        intensity_label="High Emotional Impact",
    ),
    "chills": DiscoveryProfile(
        key="chills",
        kind="emotion",
        label="Chilling & Spine-Tingling",
        icon="🧊",
        tagline="Dark twists, eerie atmosphere, and thrillers that send chills down your spine.",
        help_text="Psychological suspense, horror, haunting mysteries, and edge-of-your-seat tension.",
        keywords=(
            "horror", "thriller", "suspense", "psychological", "chilling", "eerie",
            "haunted", "ghost", "murder", "mystery", "dark", "gothic", "twist",
            "creepy", "nightmare", "serial killer", "crime", "fear", "terror",
            "noir", "supernatural", "occult", "डर", "रहस्य",
        ),
        live_queries=(
            ("The Silent Patient Alex Michaelides", "eng"),
            ("Gone Girl Gillian Flynn", "eng"),
            ("The Shining Stephen King", "eng"),
            ("And Then There Were None Agatha Christie", "eng"),
            ("Mexican Gothic Silvia Moreno-Garcia", "eng"),
        ),
        landmark_titles=(
            "the silent patient", "gone girl", "the shining", "it", "dracula",
            "frankenstein", "and then there were none", "the haunting of hill house",
            "mexican gothic", "the girl with the dragon tattoo", "the whisper man",
            "sharp objects", "the woman in the window", "तमस", "rebecca",
        ),
        accent_bg="#EDDEFF",
        accent_fg="#230841",
        accent_border="#CCA7F7",
        intensity_label="Suspense & Chills",
    ),
    "cozy_relax": DiscoveryProfile(
        key="cozy_relax",
        kind="emotion",
        label="Cozy, Calm & Relaxing",
        icon="🌿",
        tagline="Gentle, comforting stories to unwind after a long day with zero stress.",
        help_text="Warm slice-of-life tales, found family, soft magic, tea-and-rain comfort reads.",
        keywords=(
            "cozy", "comfort", "relaxing", "gentle", "slice of life", "warm",
            "found family", "healing", "calm", "peaceful", "wholesome", "charming",
            "heartwarming", "cafe", "tea", "small town", "friendship", "fairy tale",
            "children", "kindness", "village", "nature", "magic", "comforting",
        ),
        live_queries=(
            ("Before the Coffee Gets Cold", "eng"),
            ("The House in the Cerulean Sea", "eng"),
            ("A Man Called Ove Fredrik Backman", "eng"),
            ("Legends and Lattes Travis Baldree", "eng"),
            ("Malgudi Days R.K. Narayan", "eng"),
        ),
        landmark_titles=(
            "before the coffee gets cold", "the house in the cerulean sea",
            "a man called ove", "legends & lattes", "malgudi days", "the blue umbrella",
            "anxious people", "the secret garden", "anne of green gables",
            "days at the morisaki bookshop", "the wind in the willows",
            "the little prince", "the hundred-year-old man", "panchatantra",
        ),
        accent_bg="#E9F3CE",
        accent_fg="#526C03",
        accent_border="#C6DD88",
        intensity_label="Pure Relaxation",
    ),
    "inspiring": DiscoveryProfile(
        key="inspiring",
        kind="emotion",
        label="Inspiring & Uplifting",
        icon="🔥",
        tagline="Stories of resilience, hope, and courage that leave you ready to chase life.",
        help_text="Empowering novels and memoirs that reignite purpose and quiet self-doubt.",
        keywords=(
            "inspiring", "inspirational", "uplifting", "hope", "courage", "resilience",
            "triumph", "journey", "purpose", "dream", "overcoming", "survival",
            "growth", "redemption", "motivation", "transformation", "bravery", "प्रेरणा",
        ),
        live_queries=(
            ("The Alchemist Paulo Coelho", "eng"),
            ("Wings of Fire A.P.J. Abdul Kalam", "eng"),
            ("The Midnight Library Matt Haig", "eng"),
            ("Educated Tara Westover", "eng"),
        ),
        landmark_titles=(
            "the alchemist", "wings of fire", "the midnight library", "educated",
            "man's search for meaning", "the boy, the mole, the fox and the horse",
            "the pursuit of happyness", "life of pi", "the secret life of walter mitty",
            "wonder", "unbroken", "i am malala",
        ),
        accent_bg="#FFF6DB",
        accent_fg="#C2970D",
        accent_border="#F4D46F",
        intensity_label="Hopeful & Uplifting",
    ),
    "funny": DiscoveryProfile(
        key="funny",
        kind="emotion",
        label="Funny & Lighthearted",
        icon="😂",
        tagline="Sharp satire, witty banter, and laugh-out-loud adventures to brighten your day.",
        help_text="Comedic fiction, clever social satire, and playful storytelling.",
        keywords=(
            "humor", "humour", "funny", "comedy", "satire", "witty", "hilarious",
            "laugh", "comic", "parody", "irony", "absurd", "lighthearted", "mischief",
            "farce", "व्यंग्य", "हास्य",
        ),
        live_queries=(
            ("The Hitchhiker's Guide to the Galaxy", "eng"),
            ("Good Omens Terry Pratchett Neil Gaiman", "eng"),
            ("Three Men in a Boat Jerome", "eng"),
            ("Raag Darbari Shrilal Shukla", "hin"),
        ),
        landmark_titles=(
            "the hitchhiker's guide to the galaxy", "good omens", "three men in a boat",
            "raag darbari", "catch-22", "swami and friends", "a confederacy of dunces",
            "the rosie project", "bossypants", "me talk pretty one day",
            "the diary of a nobody", "mrs. funnybones",
        ),
        accent_bg="#FFF6DB",
        accent_fg="#C2970D",
        accent_border="#F4D46F",
        intensity_label="Feel-Good Laughs",
    ),
    "romantic": DiscoveryProfile(
        key="romantic",
        kind="emotion",
        label="Romantic & Deeply Emotional",
        icon="💞",
        tagline="Butterflies, slow-burn longing, tenderness, and unforgettable love stories.",
        help_text="Classic romances, modern emotional love stories, and soulful Hindi/English reads.",
        keywords=(
            "romance", "romantic", "love story", "love", "passion", "longing",
            "soulmate", "heart", "affection", "wedding", "relationship", "desire",
            "second chance", "slow burn", "प्रेम", "इश्क", "प्यार",
        ),
        live_queries=(
            ("Pride and Prejudice Jane Austen", "eng"),
            ("Normal People Sally Rooney", "eng"),
            ("The Notebook Nicholas Sparks", "eng"),
            ("October Junction Divya Prakash Dubey", "hin"),
        ),
        landmark_titles=(
            "pride and prejudice", "normal people", "the notebook", "it ends with us",
            "october junction", "jane eyre", "wuthering heights", "the time traveler's wife",
            "beach read", "people we meet on vacation", "love in the time of cholera",
            "red, white & royal blue", "call me by your name",
        ),
        accent_bg="#FFEAEF",
        accent_fg="#CD5786",
        accent_border="#FFD0DC",
        intensity_label="Tender & Romantic",
    ),
    "mind_bending": DiscoveryProfile(
        key="mind_bending",
        kind="emotion",
        label="Mind-Bending & Awe",
        icon="🌌",
        tagline="Reality-twisting plots, cosmic wonder, and ideas you'll think about for weeks.",
        help_text="Speculative sci-fi, metaphysical puzzles, and awe-inspiring worlds.",
        keywords=(
            "science fiction", "sci-fi", "time travel", "multiverse", "parallel universe",
            "dystopia", "mind-bending", "philosophical", "surreal", "reality",
            "space", "consciousness", "mystery", "epic", "imagination", "future",
            "alien", "simulation", "dream",
        ),
        live_queries=(
            ("Dark Matter Blake Crouch", "eng"),
            ("Project Hail Mary Andy Weir", "eng"),
            ("The Three-Body Problem Cixin Liu", "eng"),
            ("Piranesi Susanna Clarke", "eng"),
        ),
        landmark_titles=(
            "dark matter", "project hail mary", "dune", "1984", "the three-body problem",
            "piranesi", "recursion", "kafka on the shore", "brave new world",
            "hyperion", "slaughterhouse-five", "exhalation", "the invisible cities",
            "stories of your life and others",
        ),
        accent_bg="#EDDEFF",
        accent_fg="#4D0C98",
        accent_border="#CCA7F7",
        intensity_label="Wonder & Awe",
    ),
    "nostalgic": DiscoveryProfile(
        key="nostalgic",
        kind="emotion",
        label="Nostalgic & Bittersweet",
        icon="🥺",
        tagline="Coming-of-age tales, hometown memories, and the ache of time passing.",
        help_text="Stories that transport you back to childhood summers, friendships, and old letters.",
        keywords=(
            "nostalgia", "nostalgic", "coming of age", "childhood", "memories",
            "growing up", "youth", "hometown", "village", "family", "summer",
            "bittersweet", "letters", "generation", "small town", "india", "yaadein",
            "बचपन", "यादें",
        ),
        live_queries=(
            ("To Kill a Mockingbird Harper Lee", "eng"),
            ("The Perks of Being a Wallflower", "eng"),
            ("The Namesake Jhumpa Lahiri", "eng"),
            ("The Room on the Roof Ruskin Bond", "eng"),
        ),
        landmark_titles=(
            "to kill a mockingbird", "the perks of being a wallflower", "the namesake",
            "the room on the roof", "the god of small things", "the catcher in the rye",
            "a tree grows in brooklyn", "pather panchali", "maila anchal",
            "the shadow of the wind", "boy's life", "my family and other animals",
        ),
        accent_bg="#FFEBE6",
        accent_fg="#D12E2E",
        accent_border="#FFD0DC",
        intensity_label="Warm & Bittersweet",
    ),
}


def find_by_category_or_emotion(
    profile: DiscoveryProfile,
    db: BookDatabase,
    api: LiveBookAPI,
    target_language: Optional[str] = None,
    filter_languages: Optional[Sequence[str]] = None,
    recent_reads: Optional[Sequence[Dict[str, Any]]] = None,
    live_sync: bool = True,
    limit: int = 10,
) -> Tuple[List[Dict[str, Any]], int]:
    """Find and rank published books tailored to a learning goal, category, or novel emotion."""
    # Combine category/emotion live queries with target-language queries (for "Learn a Language")
    queries: List[Tuple[str, Optional[str]]] = list(profile.live_queries)
    keywords = list(profile.keywords)
    landmarks = list(profile.landmark_titles)

    if profile.key == "learn_language" and target_language and target_language in LEARN_LANGUAGE_OPTIONS:
        spec = LEARN_LANGUAGE_OPTIONS[target_language]
        queries = list(spec["live_queries"])
        keywords = list(spec["keywords"])
        landmarks = list(spec["landmarks"])
        if target_language not in ("eng", "any"):
            # Only append general language-learning classic (not English vocabulary builder Word Power Made Easy!)
            landmarks.append("fluent forever")

    langs_norm = [normalize_language_code(l) for l in (filter_languages or []) if l and l != "all"]
    read_ids = {str(r["book_id"]) for r in (recent_reads or [])}
    read_authors = {
        str(a or "").strip().lower()
        for r in (recent_reads or [])
        if float(r.get("user_rating") or 4.0) >= 3.5
        for a in (r.get("authors") or [r.get("author")])
        if a
    }
    read_langs = {
        str(r.get("language_code") or "")
        for r in (recent_reads or [])
        if float(r.get("user_rating") or 4.0) >= 3.5
    }

    # Check if local catalog already has enough strong matches; live-sync if sparse or requested
    all_local = db.get_all_books(languages=langs_norm or None, primary_language_only=bool(langs_norm))
    if len(all_local) < limit and langs_norm:
        all_local = db.get_all_books(languages=langs_norm or None, primary_language_only=False)

    landmark_folded = {_fold_title(t) for t in landmarks}
    quick_hits = sum(
        1 for b in all_local
        if _fold_title(b.get("title") or "") in landmark_folded
        or any(kw in f"{b.get('title','')} {b.get('genre','')} {' '.join(b.get('subjects') or [])}".lower() for kw in keywords[:8])
    )

    newly_added = 0
    if live_sync and (quick_hits < max(5, limit // 2) or profile.key == "learn_language"):
        for q, q_lang in queries[:5]:
            try:
                effective_lang = langs_norm[0] if langs_norm and profile.key != "learn_language" else q_lang
                _, added = api.search_and_store(db, query=q, language_code=effective_lang, limit=8)
                newly_added += added
            except Exception as exc:
                logger.warning("Discovery sync skipped for %r: %s", q, exc)
        if newly_added > 0:
            all_local = db.get_all_books(languages=langs_norm or None, primary_language_only=bool(langs_norm))
            if len(all_local) < limit and langs_norm:
                all_local = db.get_all_books(languages=langs_norm or None, primary_language_only=False)

    scored: List[Dict[str, Any]] = []
    seen_folded_titles: set[str] = set()

    # For "Learn a Language", avoid recommending pure fiction novels unless they are bilingual readers
    is_lang_goal = profile.key == "learn_language"

    for book in all_local:
        title = str(book.get("title") or "")
        if _is_study_guide_or_summary(title):
            continue
        ft = _fold_title(title)
        if not ft:
            continue

        author = str(book.get("author") or "")
        genre = str(book.get("genre") or "")
        subjects_list = [str(s) for s in (book.get("subjects") or [])]
        desc = str(book.get("description") or "")
        haystack = f"{title} {title} {author} {genre} {' '.join(subjects_list)} {desc}".lower()

        # Score exact landmark fit (highest precision for emotion & learning helpfulness)
        is_landmark = False
        matched_landmark_key = ""
        for lt in landmarks:
            flt = _fold_title(lt)
            if flt and (ft == flt or ft.startswith(flt + " ") or (len(flt) >= 6 and flt in ft)):
                is_landmark = True
                matched_landmark_key = flt
                break

        # Guard Cozy & Relaxing against dark murder/horror thrillers
        if profile.key == "cozy_relax" and not is_landmark:
            subj_low = f"{genre} {' '.join(subjects_list)}".lower()
            if any(bad in subj_low for bad in ("murder", "serial killer", "horror", "thriller", "suspense", "terror", "blood", "corpse")):
                continue

        # Score keyword & subject relevance
        kw_hits: List[str] = []
        for kw in keywords:
            if kw in haystack and kw not in kw_hits:
                kw_hits.append(kw)
        kw_score = min(1.0, len(kw_hits) / 4.0) if kw_hits else 0.0

        # Quality + popularity prior
        bayes = _bayesian_rating(book.get("avg_rating"), int(book.get("ratings_count") or 0))
        rating_norm = (bayes - 1.0) / 4.0
        pop_norm = _popularity_score(int(book.get("edition_count") or 1), int(book.get("ratings_count") or 0))
        quality_score = 0.60 * rating_norm + 0.40 * pop_norm

        # Keep language-learning section strictly useful (skip unrelated fiction books)
        if is_lang_goal and not is_landmark:
            if genre.lower() in ("fiction", "science fiction", "fantasy", "dark fantasy", "mystery & thriller", "romance", "young adult", "children & fairy tales", "hindi literature"):
                continue
            if kw_score < 0.25:
                continue
        if not is_landmark and kw_score == 0.0 and profile.key not in ("hindi_classics",):
            continue

        # Special boost for genuine Hindi books in Hindi Classics
        hindi_bonus = 0.35 if (profile.key == "hindi_classics" and book.get("language_code") == "hin") else 0.0

        # Subtle recent-read personalization nudge
        personal_bonus = 0.0
        book_authors_low = {str(a or "").strip().lower() for a in (book.get("authors") or [author])}
        if book_authors_low & read_authors:
            personal_bonus += 0.12
        if str(book.get("language_code") or "") in read_langs:
            personal_bonus += 0.06
        if str(book.get("book_id")) in read_ids:
            personal_bonus -= 0.08  # Don't hide in discovery browse, just nudge slightly below unread gems

        # Slight preference for clean original edition titles over "[Paperback]" / "[Play]" / "Workbook"
        edition_noise = -0.10 if any(tag in title.lower() for tag in ("[paperback]", "[play]", "workbook", "study guide", "cd rom")) else 0.0

        raw_score = (
            (0.55 if is_landmark else 0.0)
            + 0.42 * kw_score
            + 0.28 * quality_score
            + hindi_bonus
            + personal_bonus
            + edition_noise
        )

        # Build concise helpfulness / emotional reason pills
        reasons: List[str] = []
        if is_landmark:
            if profile.kind == "emotion":
                reasons.append(f"{profile.icon} Renowned for {profile.label.lower()} feel")
            elif is_lang_goal and target_language and target_language in LEARN_LANGUAGE_OPTIONS:
                reasons.append(f"{profile.icon} Top pick for {LEARN_LANGUAGE_OPTIONS[target_language]['label']}")
            else:
                reasons.append(f"{profile.icon} Top helpful pick for {profile.label}")
        if kw_hits:
            nice_hits = ", ".join(h.title() for h in kw_hits[:2])
            if profile.kind == "emotion":
                reasons.append(f"Mood signals: {nice_hits}")
            else:
                reasons.append(f"Helpful focus: {nice_hits}")
        if book_authors_low & read_authors:
            reasons.append("By an author from your recent reads")
        if not reasons:
            reasons.append(profile.intensity_label or profile.label)

        match_pct = int(round(max(42.0, min(99.0, 42.0 + min(max(raw_score, 0.0), 1.2) / 1.2 * 57.0))))

        item = dict(book)
        item["match_score"] = round(raw_score, 4)
        item["match_pct"] = match_pct
        item["reasons"] = reasons[:3]
        item["discovery_tag"] = f"{profile.icon} {profile.intensity_label or profile.label}"
        item["_landmark_key"] = matched_landmark_key
        scored.append(item)

    scored.sort(key=lambda x: (x["match_score"], int(x.get("ratings_count") or 0), int(x.get("edition_count") or 1)), reverse=True)

    # Deduplicate transliteration variants and duplicate landmark editions (keep best single edition!)
    results: List[Dict[str, Any]] = []
    author_counts: Dict[str, int] = {}
    seen_landmarks: set[str] = set()
    for item in scored:
        ft = _fold_title(item.get("title") or "")
        lm_key = str(item.pop("_landmark_key", "") or "")
        if ft in seen_folded_titles:
            continue
        if lm_key and lm_key in seen_landmarks:
            continue
        a_key = str(item.get("author") or "").split(",")[0].strip().lower()
        if author_counts.get(a_key, 0) >= 2 and len(scored) > limit * 2:
            continue
        seen_folded_titles.add(ft)
        if lm_key:
            seen_landmarks.add(lm_key)
        author_counts[a_key] = author_counts.get(a_key, 0) + 1
        results.append(item)
        if len(results) >= limit:
            break

    return results, newly_added


def seed_discovery_highlights(db: BookDatabase, api: LiveBookAPI, progress_callback=None) -> Dict[str, Any]:
    """Fetch key published books across habits, language learning, and core novel emotions."""
    seed_list: List[Tuple[str, Optional[str], int]] = [
        # Language learning essentials
        ("Word Power Made Easy Norman Lewis", "eng", 4),
        ("Fluent Forever Gabriel Wyner", "eng", 4),
        ("Complete Hindi Rupert Snell", "eng", 4),
        ("English Grammar in Use Raymond Murphy", "eng", 4),
        ("Genki Japanese textbook", "eng", 4),
        # Habit building
        ("The Power of Habit Charles Duhigg", "eng", 4),
        ("Tiny Habits BJ Fogg", "eng", 4),
        ("Deep Work Cal Newport", "eng", 4),
        # Finance & wellbeing
        ("The Psychology of Money Morgan Housel", "eng", 4),
        ("Ikigai Hector Garcia", "eng", 4),
        # Heartbreaking novels
        ("The Kite Runner Khaled Hosseini", "eng", 4),
        ("A Thousand Splendid Suns Khaled Hosseini", "eng", 4),
        ("The Book Thief Markus Zusak", "eng", 4),
        # Chilling / suspense
        ("The Silent Patient Alex Michaelides", "eng", 4),
        ("Gone Girl Gillian Flynn", "eng", 4),
        ("And Then There Were None Agatha Christie", "eng", 4),
        # Cozy & relaxing
        ("Before the Coffee Gets Cold", "eng", 4),
        ("A Man Called Ove Fredrik Backman", "eng", 4),
        ("Malgudi Days R.K. Narayan", "eng", 4),
        # Inspiring / funny / nostalgic
        ("The Alchemist Paulo Coelho", "eng", 4),
        ("Wings of Fire A.P.J. Abdul Kalam", "eng", 4),
        ("The Midnight Library Matt Haig", "eng", 4),
        ("To Kill a Mockingbird Harper Lee", "eng", 4),
        ("Dark Matter Blake Crouch", "eng", 4),
    ]
    total_added = 0
    for idx, (q, lang, lim) in enumerate(seed_list, start=1):
        _, added = api.search_and_store(db, query=q, language_code=lang, limit=lim)
        total_added += added
        if progress_callback:
            progress_callback(idx, len(seed_list), q, added)
    return {"queries": len(seed_list), "added": total_added, "total_books": db.book_count()}
