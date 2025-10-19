from pathlib import Path
from turtle import forward
from networkx import dfs_edges
import pandas as pd
import torch 
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    #np.random.seed(seed)
    #random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

#loading data

training_datapath = Path("kaggle/fashion-mnist_train.csv")
test_datapath = Path("kaggle/fashion-mnist_test.csv")

train_data = pd.read_csv(training_datapath).drop(index=0)
validate_data = train_data[-10000:]
train_data = train_data[:-10000]

test_data = pd.read_csv(test_datapath).drop(index=0)

#labels
train_label = train_data.iloc[:,0]
train_data = train_data.iloc[:,1:]

validate_label = validate_data.iloc[:,0]
validate_data = validate_data.iloc[:,1:]

test_label = test_data.iloc[:,0]
test_data = test_data.iloc[:,1:]

print(test_label.shape)
print(test_data.shape)
print(validate_label.shape)
print(validate_data.shape)
print(train_label.shape)
print(train_data.shape)


#convert to tensor and normalize 
train_data = torch.tensor(train_data.values, dtype=torch.float32)/255.0
train_label = torch.tensor(train_label.values, dtype=torch.long)
validate_data = torch.tensor(validate_data.values, dtype=torch.float32)/255.0
validate_label = torch.tensor(validate_label.values, dtype=torch.long)
test_data = torch.tensor(test_data.values, dtype=torch.float32)/255.0
test_label = torch.tensor(test_label.values, dtype=torch.long)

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
        outputs = self.forward(x)
        loss = criterion(outputs,y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return loss.item()
    
    def accuracy(self,x,y):
        outputs = self.forward(x)
        _, preds = torch.max(outputs, dim=1)
        return (preds == y).float().mean().item()


#my baseline model 
modelo = FeedforwardNeuralNetModel(input_dim=784, hidden_dim=128, output_dim=10)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(modelo.parameters(), lr=0.001)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

for epoch in range(10):
    modelo.train()
    total_loss = 0
    batches = 0

    for i, (images,labels) in enumerate(train_loader):
        loss = modelo.train_model(images,labels,criterion,optimizer)
        total_loss += loss
        batches += 1

        if i % 100 == 0:
            print(f'Epoch {epoch}, Batch {i}, Loss: {loss}')
            
            
    print(f'Epoch {epoch}, Loss: {total_loss / batches}')


#create validation dataloader 
validate_loader = DataLoader(validate_dataset, batch_size=64, shuffle=False)
#final accuracy on validation set
modelo.eval()
correct = 0
total = 0

with torch.no_grad():
    for images, labels in validate_loader:
        outputs = modelo.forward(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
final_accuracy = correct / total
print(f'Final accuracy on validation set: {final_accuracy}')


def train_and_evaluate(model, train_dataset, validate_dataset, criterion, optimizer):
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

    for epoch in range(10):
        model.train()
        total_loss = 0
        batches = 0

        for i, (images,labels) in enumerate(train_loader):
            loss = model.train_model(images,labels,criterion,optimizer)

    #create validation dataloader 
    validate_loader = DataLoader(validate_dataset, batch_size=64, shuffle=False)
    #final accuracy on validation set
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in validate_loader:
            outputs = modelo.forward(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    final_accuracy = correct / total
    return final_accuracy


#hyperparameter tuning 
def hyperparameter_tuning(model, criterion,train_dataset, validate_dataset):

    set_seed(42)

    data = []
    #data.append

    learning_rates = [0.1, 0.01, 0.001]
    optimizers = [torch.optim.Adam, torch.optim.SGD, torch.optim.RMSprop]
    optimizer_name = ["Adam", "SGD", "RMSprop"]
    activations = [torch.relu, torch.sigmoid]
    activations_name = ["ReLU", "Sigmoid"]

    for lr in learning_rates:
        for o,opt in enumerate(optimizers):
            for a,act in enumerate(activations):
                #modelo = FeedforwardNeuralNetModel(input_dim=784, hidden_dim=128, output_dim=10)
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


my_table = hyperparameter_tuning(modelo, criterion, train_dataset, validate_dataset)
my_table.to_csv("hyperparameter_tuning_results.csv", index=True)