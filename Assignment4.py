from pathlib import Path
from turtle import forward
import pandas as pd
import torch 
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn
import torch.nn.functional as F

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

#create datasets 
train_dataset = TensorDataset(train_data, train_label)
validate_dataset = TensorDataset(validate_data,validate_label)
test_dataset= TensorDataset(test_data,test_label)

#build my neural network class
class FeedforwardNeuralNetModel(nn.Module):
    def __init__(self, input_dim,hidden_dim,output_dim):
        super(FeedforwardNeuralNetModel,self).__init__()
        self.fc1 = nn.Flatten()
        #hidden layer 1 - 128 neurons, ReLU activation
        self.fc2 = nn.Linear(input_dim, hidden_dim)
        #hidden layer 2 - 64 neurons , ReLU activation
        hidden2_dim = int(hidden_dim / 2)
        self.fc3 = nn.Linear(hidden_dim, hidden2_dim)
        #output layer - 10 neurons (one for each class)
        self.fc4 = nn.Linear(hidden2_dim, output_dim)

    def forward(self,x):
        x = self.fc1(x)
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        y = self.fc4(x)
        
        return y
    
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

#train model for 10 epochs and record final accuracy on validation set

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
#validate_loader = DataLoader(validate_dataset, batch_size=64, shuffle=False)

for epoch in range(10):
    for i, (images,labels) in enumerate(train_loader):
        outputs = modelo.train_model(images,labels,criterion,optimizer)
    print(f'Epoch {epoch}, Batch {i}, Loss: {outputs}')

#final accuracy on validation set
modelo.eval()

correct = 0
total = 0

with torch.no_grad():
    for images, labels in validate_dataset:
        outputs = modelo.forward(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

final_accuracy = correct / total
print(f'Final accuracy on validation set: {final_accuracy}')