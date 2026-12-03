
# **Machine Learning Projects**
This repo contains my machine learning projects. Here I write the project README's, so you only have to read one README and not like 5.


## **[Math 5465:](/Math-5465/)**
In this project, I implement the algorithms I learned from **Math 5465 - Mathematics of Machine Learning and Data Analysis 1** (in fall 2026).

The implementations are done purely with `numpy` and `matplotlib.pyplot` (for graphing).

So far, the algorithms include **Principal Component Analysis (PCA)**, **Support Vector Machines (SVM) (One-vs-Rest)**, and a **Neural Network (feed-forward)**. Yes, I had to learn back-propogation to implement the algorithm, and yes, it was miserable.

The algorithms were tested on the **MNIST** dataset.

Conventions I will try to use:
- `fit(X,y)`Learn from data	(Supervised models)
- `fit(X)` Learn from data	(Unsupervised models)
- `predict(X)` Generate predictions (Classifiers and regressors)
- `transform(X)` Transform input data (Transformers, like PCA)
- `score(X, y)` Evaluate model (Supervised models)

#### **Resume Description:**
**MNIST Digit Classification | NumPy**
- Implemented PCA, a one-vs-rest SVM with a smooth hinge-loss approximation, and a feedforward neural network with mini-batch backpropagation.
- Evaluated both classifiers on 8,400 held-out MNIST images, achieving 92.69% accuracy with the neural network and 90.44% with the SVM.


## **[Analysis-on-Procrastination](/Analysis-on-Procrastination/)**

I needed to learn machine learning, and hence, this project was created. This was one of my earlier projects, done (I believe) in summer 2026. 

The dataset is some basic dataset from **Kaggle**, and I used libraries like `sklearn`, `pandas`, `numpy`, `seaborne`, and `tensorflow`.

Did do bunch of sklearn models like tree and regression.
Did make cool graphs from seaborn like confusion matrix.
Did build neural network with tensorflow because cool.

To see project specifics, read [the paper](/Analysis-on-Procrastination/paper.pdf).

Actually, I did more stuff that I didn't add to the paper. See the `logistic-regression.ipynb` notebook for smaller details, or check out the main `neural-network.ipynb` notebook for the original results

Lol: turns out, the entire dataset is synthetic, so the project is kinda useless but was still fun to do.

You can also directly check out the [GitHub Repo](https://github.com/Pancakehead1800/Analysis-on-Procrastination).

#### **Resume Description:**
**Procrastination Prediction Study | scikit-learn, TensorFlow**
- Compared regression, nearest-neighbor, tree, and neural-network models for predicting low, medium, or high procrastination from 2,000 synthetic student records.
- Achieved 87.5% accuracy with a neural network and 86.5% with k-nearest neighbors. Used confusion matrices to identify which procrastination levels the models confused most often.



## **[Snake AI](/Snake-AI/)**

This project includes me essentially copying code from a video that teaches how to make a neural network using `Py-Torch` learn to play the game **Snake**. This was the first machine learning project I did (probably 2024). Unfortunately, I later had AI try to clean up the project folder and it totally changed everything. I have not looked inside the `snake_ai` folder, but that's okay because I didn't understand the code when writing it either.

#### **Resume Description:**
**Snake Reinforcement Learning | PyTorch, Pygame**
- Adapted a Q-learning tutorial to train a Snake agent to choose among three actions: move straight, turn left, or turn right.
- The agent uses 15 features encoding collision risk, heading, food direction, and repeated positions. It samples past moves from a replay buffer to train its Q-network.




## **[Minesweeperk AI](/Minesweeper-AI/)**

This project folder is very similar to the `Snake-AI` project of main. This project followed up on that one, in which I moved from trying to teach an AI to plane **Snake** to trying to teach it to play **Minesweeper**. Indeed, this project would've been much harder if I were to trying to get good results. The AI never did good though, which is kind of obvious as I didn't even know what a **sliding window** was at the time even though it would've been the most relevant method given that I still wanted to use neural nets. Again, like the snake project of mine, I had AI try to clean this folder up, and now I don't know what's happening in it. Frankly though, I care even less for this one than I do the snake one.

#### **Resume Description:**
**Minesweeper Agent Experiments | Python, PyTorch**
- Explored dense Q-networks for selecting which cell to reveal in Minesweeper and investigated the limits of fixed-size inputs across board sizes.
- The playable environment exposes visible clues and legal moves through an agent interface. Move selection in the current agent remains unfinished.



## **[Old Neural Networks](/Old-Neural-Networks/)**

A long time ago (probably 2025, maybe 2024?), I was interested in neural networks because that was all I knew about artifiical intelligence and machine learning. I watched a few videos (mainly the one by Sebastian Lague), and painfully tried to implement the algorithms in **Python**, whereas he used **C#**. Note that I heavily relied on AI and other videos for actually implementing the code, and I did *not* understand how back-propogation worked, probably because I didn't even know basic multivariable calculus back then.

The neural network in `numpy` is in the ``nn_numpy.ipynb``, and another neural network made in `Py-Torch` is in the `nn_torch.ipynb` file. I also made the `drawing.py` file such that you can draw your own digits to see how the model performs on them (because I again used the MNIST dataset).

#### **Resume Description:**
**Interactive Handwritten Digit Recognition | NumPy, PyTorch, Pygame**
- Adapted tutorial-based neural networks in NumPy and PyTorch to classify handwritten digits from MNIST.
- Built a Pygame drawing interface that passes hand-drawn digits to the NumPy model and displays its predictions.



## **Math 5465 Group Project | In Progress**
- Selecting a dataset and defining the prediction task.
