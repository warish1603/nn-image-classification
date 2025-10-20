from pathlib import Path
from turtle import forward
from networkx import dfs_edges
import pandas as pd
import torch 
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
sns.set(style="whitegrid")

#setting random seed to ensure output is the same 
torch.manual_seed(42)


#loading data
training_datapath = Path("kaggle/fashion-mnist_train.csv")
test_datapath = Path("kaggle/fashion-mnist_test.csv")

train_df = pd.read_csv(training_datapath).drop(index=0)

#split into training and validation sets
validate_df = train_df[-10000:]
train_df = train_df[:-10000]

test_df = pd.read_csv(test_datapath).drop(index=0)

#labels
train_df_label = train_df.iloc[:,0]
train_df = train_df.iloc[:,1:]

validate_df_label = validate_df.iloc[:,0]
validate_df = validate_df.iloc[:,1:]

test_df_label = test_df.iloc[:,0]
test_df = test_df.iloc[:,1:]


#convert to tensor and normalize 
train_data = torch.tensor(train_df.values, dtype=torch.float32)/255.0
train_label = torch.tensor(train_df_label.values, dtype=torch.long)
validate_data = torch.tensor(validate_df.values, dtype=torch.float32)/255.0
validate_label = torch.tensor(validate_df_label.values, dtype=torch.long)
test_data = torch.tensor(test_df.values, dtype=torch.float32)/255.0
test_label = torch.tensor(test_df_label.values, dtype=torch.long)

label_names = ["T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

def display(image,label):
    plt.imshow(image,cmap='gray')
    plt.title(f"Label: {label}", fontsize=14, fontweight='bold')
    plt.show()
    plt.savefig(f'image_{label}.png')  
    plt.close()

for i in range(49000,49003):
    img = train_data[i].view(28,28)
    lbl = label_names[train_label[i]]
    display(img,lbl)

#create datasets 
train_dataset = TensorDataset(train_data, train_label)
validate_dataset = TensorDataset(validate_data,validate_label)
test_dataset= TensorDataset(test_data,test_label)

#build my neural network class
class FeedforwardNeuralNetModel(nn.Module):

    #act_func = torch.relu

    def __init__(self, input_dim,hidden_dim,output_dim, activation = torch.relu):
        super(FeedforwardNeuralNetModel,self).__init__()
        #self.fc1 = nn.Flatten()
        #hidden layer 1 - 128 neurons, ReLU activation
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        #hidden layer 2 - 64 neurons , ReLU activation
        hidden2_dim = int(hidden_dim / 2)
        self.fc2 = nn.Linear(hidden_dim, hidden2_dim)
        #output layer - 10 neurons (one for each class)
        self.fc3 = nn.Linear(hidden2_dim, output_dim)
        self.act_func = activation

    def forward(self,x):
        #x = self.fc1(x)
        x = self.act_func(self.fc1(x))
        x = self.act_func(self.fc2(x))
        y = self.fc3(x)
        
        return y
    
    def change_activation(self,function):
        self.act_func = function

    #training function
    def train_model(self,x,y,criterion,optimizer):
        output = self.forward(x)
        loss = criterion(output,y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return loss.item()
    
    def accuracy(self,x,y):
        outputs = self.forward(x)
        _, preds = torch.max(outputs, dim=1)
        return (preds == y).float().mean().item()

#training and evaluation function
def train_and_evaluate(model, train_dataset, validate_dataset, criterion, optimizer):
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

    losses = []

    for i, epoch in enumerate(range(10)):
        model.train()
        total_loss = 0
        batches = 0

        for i_batch, (images,labels) in enumerate(train_loader):
            loss = model.train_model(images,labels,criterion,optimizer)
            total_loss += loss
            batches += 1

        losses.append(total_loss / batches)  


    #create validation dataloader 
    validate_loader = DataLoader(validate_dataset, batch_size=64, shuffle=False)
    #final accuracy on validation set
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in validate_loader:
            outputs = model.forward(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    final_accuracy = correct / total
    return final_accuracy, losses


#my baseline model 
modelo = FeedforwardNeuralNetModel(input_dim=784, hidden_dim=128, output_dim=10)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(modelo.parameters(), lr=0.001)

base_final_accuracy, base_losses = train_and_evaluate(modelo, train_dataset, validate_dataset, criterion, optimizer)


print(f'Final accuracy on validation set: {base_final_accuracy}')


#hyperparameter tuning 
def hyperparameter_tuning(train_dataset, validate_dataset):

    torch.manual_seed(42)

    data = []
    #data.append

    learning_rates = [0.1, 0.01, 0.001]
    optimizers = [torch.optim.Adam, torch.optim.SGD, torch.optim.RMSprop]
    optimizer_name = ["Adam", "SGD", "RMSprop"]
    activations = [torch.relu, torch.sigmoid, torch.tanh]
    activations_name = ["ReLU", "Sigmoid", "Tanh"]

    for lr in learning_rates:
        for o,opt in enumerate(optimizers):
            for a,act in enumerate(activations):
                model = FeedforwardNeuralNetModel(input_dim=784, hidden_dim=128, output_dim=10)
                model.change_activation(act)
                criterion = nn.CrossEntropyLoss()
                optimizer = opt(model.parameters(), lr=lr)

                print(f"Learning rate: {lr}, Optimizer: {optimizer_name[o]}, Activation function: {activations_name[a]}")
                final_acc = train_and_evaluate(model, train_dataset, validate_dataset, criterion, optimizer)
                print(f"Final Accuracy: {final_acc}")
                this = [lr,optimizer_name[o],activations_name[a],final_acc]
                data.append(this)

    hyperparam_table = pd.DataFrame(data,columns=["Learning Rate","Optimizer", "Activation Function", "Validation Accuracy"])     
    return hyperparam_table           


"""
my_table = hyperparameter_tuning(train_dataset, validate_dataset)
my_table.to_csv("hyperparameter_tuning_results.csv", index=True)
"""

#Analysis 
#Hyperparameter Impact Visualization

def create_hyperparameter_heatmap(results_df):
    results_df = pd.read_csv(results_df)

    # Pivot the data for heatmap
    heatmap_data = results_df.pivot_table(
        index=['Optimizer', 'Activation Function'], 
        columns='Learning Rate', 
        values='Validation Accuracy'
    )
    
    # Create the heatmap
    plt.figure(figsize=(12, 8))
    sns.heatmap(
        heatmap_data, 
        annot=True, 
        fmt='.3f', 
        cmap='RdYlGn', 
        center=0.5,
        cbar_kws={'label': 'Validation Accuracy'}
    )
    
    plt.title('Hyperparameter Tuning Results\nValidation Accuracy Comparison', 
              fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Learning Rate', fontsize=12)
    plt.ylabel('Optimizer + Activation', fontsize=12)
    plt.tight_layout()
    plt.savefig("hyperparameter_combinations_heatmap.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    return heatmap_data

heatmap_data = create_hyperparameter_heatmap("hyperparameter_tuning_results.csv")
print(heatmap_data)

#loss curves for baseline vs best model
#single best performing model
#0.001, Adam, Tanh

best_model = FeedforwardNeuralNetModel(input_dim=784, hidden_dim=128, output_dim=10)
best_model.change_activation(torch.tanh)
best_criterion = nn.CrossEntropyLoss()
best_optimizer = torch.optim.Adam(best_model.parameters(), lr=0.001)

best_final_accuracy, best_losses = train_and_evaluate(best_model, train_dataset, validate_dataset, best_criterion, best_optimizer)
print(f'Best Final accuracy on validation set: {best_final_accuracy}')

#table with loss and epochs 
def loss_curves(base_losses,best_losses):

    epochs = range(1,len(base_losses)+1)
    plt.figure(figsize=(10,6))
    plt.plot(epochs, base_losses, label='Baseline Model Loss', marker='o')
    plt.plot(epochs, best_losses, label='Best Model Loss', marker='o')
    plt.title('Validation Loss Curves')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid()
    plt.show()
    plt.savefig("base_vs_best_loss_curves.png", dpi=300, bbox_inches='tight')

loss_curves(base_losses,best_losses)

def predictions(model, data):
    predictions = []
    model.eval()
    with torch.no_grad():
        outputs = model.forward(data)
        _, predicted = torch.max(outputs.data, 1)
        predictions = predicted.tolist()
    #print(f"Predictions: {predictions}")
    return predictions


#confusion matrix on best model 
best_predictions = predictions(best_model,validate_data)

def confusion_matrix_plot(validate_label, best_predictions):
    my_confusion_matrix = confusion_matrix(validate_label, best_predictions)
    plt.figure(figsize=(12, 10))
    sns.heatmap(my_confusion_matrix, 
                annot=True, 
                fmt='d', 
                cmap='Blues',
                xticklabels=label_names,
                yticklabels=label_names)
    
    plt.title('Confusion Matrix - Best Model', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig("confusion_matrix_best_model.png", dpi=300, bbox_inches='tight')
    plt.show()

confusion_matrix_plot(validate_label, best_predictions)

