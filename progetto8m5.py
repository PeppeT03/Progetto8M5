# ============================================================
# PROGETTO 8: descrivere un'immagine con una frase
#
# 1. EfficientNetB0 trasforma ogni Pokemon in 1280 numeri
# 2. Dalle frasi ricaviamo tanti piccoli esercizi
# 3. Il modello impara a indovinare la parola successiva
# 4. Lo proviamo su Pokemon che non ha mai visto
# ============================================================

import os

# Keras usera' PyTorch. Va scritto prima di importare keras
os.environ["KERAS_BACKEND"] = "torch"

import keras                          # per creare e addestrare il modello
import matplotlib.pyplot as plt       # per i disegni
import numpy as np                    # per le file di numeri
from datasets import load_dataset     # per scaricare i Pokemon

# --- IMPOSTAZIONI ---
FILE_NUMERI = "pokemon_numeri.npy"       # qui salviamo i numeri delle immagini
FILE_MODELLO = "pokemon_modello.keras"   # qui salviamo il modello addestrato
EPOCHE = 15                              # quante volte ripassa tutti gli esercizi
QUANTI_VERIFICA = 83                     # Pokemon tenuti da parte per la prova


# --- FUNZIONI PER LE FRASI ---

# "A red cat." diventa "startseq a red cat endseq"
def prepara_frase(testo):
    # Tutto minuscolo, senza virgole e punti
    testo = testo.lower().replace(",", "").replace(".", "")
    # startseq = si comincia, endseq = la frase e' finita
    return "startseq " + testo.strip() + " endseq"


# Da una frase ricava gli esercizi: (parole gia' viste, parola da indovinare)
def crea_esercizi(frase):
    parole = frase.split()
    esercizi = []

    # Partiamo da 1: la parola 0 e' startseq, che non si indovina
    for i in range(1, len(parole)):
        contesto = parole[:i]      # le prime i parole
        da_indovinare = parole[i]  # la parola in posizione i
        esercizi.append((contesto, da_indovinare))

    return esercizi


# --- FUNZIONE PER LE IMMAGINI ---

# Trasforma ogni immagine in una fila di 1280 numeri
def immagini_in_numeri(dati):
    # weights="imagenet"  -> usa quello che ha gia' imparato
    # include_top=False   -> togli la parte che sceglie la classe
    # pooling="avg"       -> una sola fila di numeri per immagine
    occhi = keras.applications.EfficientNetB0(
        include_top=False, weights="imagenet", pooling="avg")
    occhi.trainable = False  # congelato: non deve cambiare

    # Tutte le immagini a colori e della stessa misura, 224 x 224
    immagini = []
    for riga in dati:
        immagine = riga["image"].convert("RGB").resize((224, 224))
        immagini.append(np.array(immagine))

    # batch_size=32: guarda 32 immagini alla volta
    return occhi.predict(np.array(immagini), batch_size=32)


# --- CARICHIAMO I DATI ---

# 833 Pokemon, ognuno con "image" (immagine) ed "en_text" (frase in inglese)
dati = load_dataset("svjack/pokemon-blip-captions-en-zh", split="train")

# Il calcolo e' lento: lo facciamo una volta sola e salviamo il risultato
if os.path.exists(FILE_NUMERI):
    numeri = np.load(FILE_NUMERI)
else:
    numeri = immagini_in_numeri(dati)
    np.save(FILE_NUMERI, numeri)

print("Forma dei numeri:", numeri.shape)  # (833 Pokemon, 1280 numeri)


# --- DIVIDIAMO: CHI SI STUDIA E CHI SERVE PER LA PROVA ---

# Mescoliamo gli indici. Con 42 fisso, l'ordine e' uguale a ogni avvio
ordine = np.random.default_rng(42).permutation(len(dati))
verifica = ordine[:QUANTI_VERIFICA]  # i primi 83: mai studiati
studio = ordine[QUANTI_VERIFICA:]    # gli altri 750: servono per imparare

# Prepariamo tutte le frasi
frasi = [prepara_frase(testo) for testo in dati["en_text"]]


# --- LE PAROLE DIVENTANO NUMERI ---

# Tutte le parole studiate, una volta sola e in ordine alfabetico
parole_studio = sorted(set(parola for i in studio for parola in frasi[i].split()))

# VOCABOLARIO: ogni parola ha il suo codice, da 1 in su
# Lo 0 e' riservato ai posti vuoti
numero_di = {parola: n + 1 for n, parola in enumerate(parole_studio)}

# La frase piu' lunga decide quanti posti servono
LUNGHEZZA = max(len(frasi[i].split()) for i in studio)


# ["startseq", "a", "red"] diventa [codice, codice, codice, 0, 0, 0, ...]
def parole_in_numeri(parole):
    fila = [numero_di[parola] for parola in parole]  # stesso ordine della frase
    return fila + [0] * (LUNGHEZZA - len(fila))      # zeri nei posti vuoti


# --- PREPARIAMO TUTTI GLI ESERCIZI ---

x_immagini = []  # cosa vede: i 1280 numeri dell'immagine
x_parole = []    # cosa vede: le parole scritte finora
y = []           # cosa deve indovinare: il codice della parola dopo

for i in studio:
    for contesto, da_indovinare in crea_esercizi(frasi[i]):
        x_immagini.append(numeri[i])
        x_parole.append(parole_in_numeri(contesto))
        y.append(numero_di[da_indovinare])

# Keras lavora con gli array di NumPy, non con le liste
x_immagini = np.array(x_immagini)
x_parole = np.array(x_parole)
y = np.array(y)

print("Pokemon da studiare:", len(studio))
print("Pokemon per la verifica:", len(verifica))
print("Parole nel vocabolario:", len(numero_di))
print("Posti per ogni frase:", LUNGHEZZA)
print("Esercizi totali:", len(y))


# --- IL MODELLO: DUE RAMI CHE SI UNISCONO ---

def crea_modello():
    # RAMO IMMAGINE: dai 1280 numeri a 256
    ingresso_immagine = keras.Input(shape=(1280,))
    # Dropout spegne a caso meta' dei numeri: aiuta a non imparare a memoria
    a = keras.layers.Dropout(0.5)(ingresso_immagine)
    a = keras.layers.Dense(256, activation="relu")(a)

    # RAMO PAROLE
    ingresso_parole = keras.Input(shape=(LUNGHEZZA,))
    # Embedding: ogni codice diventa 128 numeri. mask_zero ignora i posti vuoti
    # Il +1 serve perche' c'e' anche il codice 0
    b = keras.layers.Embedding(len(numero_di) + 1, 128, mask_zero=True)(ingresso_parole)
    b = keras.layers.Dropout(0.5)(b)
    # LSTM: legge le parole in ordine e ricorda quelle precedenti
    b = keras.layers.LSTM(256)(b)

    # FUSIONE: le due file attaccate, 256 + 256 = 512 numeri
    unione = keras.layers.Concatenate()([a, b])
    c = keras.layers.Dense(256, activation="relu")(unione)

    # DECISIONE: una probabilita' per ogni parola del vocabolario
    uscita = keras.layers.Dense(len(numero_di) + 1, activation="softmax")(c)

    # Due ingressi, una uscita
    modello = keras.Model(inputs=[ingresso_immagine, ingresso_parole], outputs=uscita)
    modello.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    return modello


# --- ADDESTRAMENTO ---

# Se il modello e' gia' salvato lo ricarichiamo, altrimenti lo addestriamo
# Per riaddestrarlo, cancella il file pokemon_modello.keras
if os.path.exists(FILE_MODELLO):
    modello = keras.models.load_model(FILE_MODELLO)
else:
    modello = crea_modello()
    # Vede immagine + parole, e deve indovinare y
    modello.fit([x_immagini, x_parole], y, epochs=EPOCHE, batch_size=64)
    modello.save(FILE_MODELLO)


# --- IL MODELLO SCRIVE ---

# Il vocabolario al contrario: dal codice alla parola
parola_di = {n: parola for parola, n in numero_di.items()}


# Scrive la descrizione del Pokemon numero i, una parola alla volta
def descrivi(i):
    parole = ["startseq"]  # si parte sempre da qui

    while len(parole) < LUNGHEZZA:
        # Il modello guarda l'immagine e le parole scritte finora
        # reshape(1, 1280) vuol dire: un solo Pokemon, 1280 numeri
        immagine = numeri[i].reshape(1, 1280)
        fila = np.array([parole_in_numeri(parole)])
        probabilita = modello.predict([immagine, fila], verbose=0)[0]

        # argmax trova il codice con la probabilita' piu' alta
        nuova = parola_di.get(int(probabilita.argmax()), "endseq")

        # endseq vuol dire: la frase e' finita
        if nuova == "endseq":
            break

        # La parola nuova rientra nella frase, e si ricomincia
        parole.append(nuova)

    return " ".join(parole[1:])  # la frase senza startseq


# --- LA PROVA: 6 POKEMON MAI STUDIATI ---

plt.figure(figsize=(14, 9))

# [6:12] = dal numero 6 al 12 escluso, cioe' 6 Pokemon della verifica
for posto, i in enumerate(verifica[6:12]):
    i = int(i)
    scritta = descrivi(i)

    # Confrontiamo la frase del dataset con quella del modello
    print(f"\nPokemon {i}")
    print("  Nel dataset:", dati[i]["en_text"])
    print("  Il modello: ", scritta)

    # Il disegno: 2 righe, 3 colonne. I posti partono da 1
    plt.subplot(2, 3, posto + 1)
    plt.imshow(dati[i]["image"])
    plt.title(f"{i}: {scritta}", fontsize=8)
    plt.axis("off")

plt.tight_layout()
plt.savefig("pokemon8m5.png", dpi=300)  # salva l'immagine, prima di mostrarla
plt.show()