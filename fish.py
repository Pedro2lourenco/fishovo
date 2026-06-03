from sklearn.datasets import load_iris
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from matplotlib.colors import ListedColormap
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import ConfusionMatrixDisplay
import numpy as np
from sklearn.preprocessing import LabelEncoder


df = pd.read_csv(r'C:\Users\Pedro\Documents\fishovo\fish_data.csv')

#print(df.head(10))
#print(df.describe())

sns.pairplot(df,hue='species')
plt.savefig('pairplot_fish.png', dpi=300, bbox_inches='tight')
plt.show()


X = df[['length', 'weight']]
y = df['species']

abreviacoes = {
    'Anabas testudineus':'AT',
    'Coilia dussumieri':'CD',
    'Otolithoides biauritus':'OB',
    'Otolithoides pama':'OP',
    'Pethia conchonius':'PC',
    'Polynemus paradiseus':'PP',
    'Puntius lateristriga':'PL',
    'Setipinna taty':'ST',
    'Sillaginopsis panijus':'SP'
}

ova = LogisticRegression(multi_class='ovr',solver='liblinear')
ova.fit(X,y)

ovo = OneVsOneClassifier(LogisticRegression(solver='liblinear'))
ovo.fit(X,y)

prev_ovo,prev_ova = ovo.predict(X),ova.predict(X)
acc_ovo,acc_ova = accuracy_score(y,prev_ovo),accuracy_score(y,prev_ova)

print(acc_ovo,acc_ova)

fig, ax = plt.subplots(1, 2, figsize=(12, 5))

ConfusionMatrixDisplay.from_predictions(y, prev_ova,display_labels=list(abreviacoes.values()), cmap='Blues', ax=ax[0])
ax[0].set_title('OvA')
ConfusionMatrixDisplay.from_predictions(y, prev_ovo,display_labels=list(abreviacoes.values()), cmap='Greens', ax=ax[1])
ax[1].set_title('OvO')
plt.savefig('cm_fish.png', dpi=300, bbox_inches='tight')
plt.show()

print(classification_report(y, prev_ova))
print(classification_report(y, prev_ovo))

le = LabelEncoder()
y_num = le.fit_transform(y)


ova_plot = LogisticRegression(
    multi_class='ovr',
    solver='liblinear'
)

ovo_plot = OneVsOneClassifier(
    LogisticRegression(
        solver='liblinear'
    )
)

ova_plot.fit(X, y_num)
ovo_plot.fit(X, y_num)

X_np = X.to_numpy()


x_min, x_max = X_np[:, 0].min() - 1, X_np[:, 0].max() + 1
y_min, y_max = X_np[:, 1].min() - 1, X_np[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 300),
    np.linspace(y_min, y_max, 300)
)

grid = np.c_[xx.ravel(), yy.ravel()]


Z_ova = ova_plot.predict(grid).reshape(xx.shape)
Z_ovo = ovo_plot.predict(grid).reshape(xx.shape)


cores = plt.cm.tab10(np.linspace(0, 1, len(le.classes_)))
bg = ListedColormap(cores)

fig, ax = plt.subplots(1, 2, figsize=(16, 7))

ax[0].contourf(
    xx,
    yy,
    Z_ova,
    alpha=0.30,
    cmap=bg
)

for i, especie in enumerate(le.classes_):

    idx = np.where(y_num == i)

    ax[0].scatter(
        X_np[idx, 0],
        X_np[idx, 1],
        label=abreviacoes[especie],
        edgecolor='black',
        s=25
    )

ax[0].set_title('OvA')
ax[0].set_xlabel('Length')
ax[0].set_ylabel('Weight')

ax[1].contourf(xx,yy,
    Z_ovo,
    alpha=0.30,
    cmap=bg
)

for i, especie in enumerate(le.classes_):

    idx = np.where(y_num == i)

    ax[1].scatter(X_np[idx, 0],X_np[idx, 1],label=abreviacoes[especie],edgecolor='black',s=25)

ax[1].set_title('OvO')
ax[1].set_xlabel('Length')
ax[1].set_ylabel('Weight')


handles, labels = ax[0].get_legend_handles_labels()

fig.legend(handles,labels,loc='upper center',ncol=9,bbox_to_anchor=(0.5, 1.05))

plt.tight_layout()

plt.savefig(r'C:\Users\Pedro\Documents\fishovo\decision_boundaries.png',dpi=300,bbox_inches='tight')

plt.show()