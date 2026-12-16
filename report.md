---
geometry: margin=2.54cm
---

Motorsport is a high tech, data-driven industry. Across one race, teams are using hundreds of sensors to collect millions of data points. In a sport where one strategical decision can lose a championship, forecasting is one of the most valuable resources to a race team.

In this project, I would like to capture a small portion of this environment by building a pipeline to predict the optimal laps to make a pitstop partially through a stint. This process will start by collecting public facing data, then selecting the best model for predicting a lap time based on previous data, then simulating race runs to find the optimal route. The main model in this project will be trained to predict a car's lap time one lap in advance using data from previous laps. This will be used to iteratively N laps in a race run, and be used in other algorithms.

# Collecting Data

While I don't have access to high-level data like a real race team, a lot of information can be gathered from public facing data. All of the statistics in this project will be collected with a script that parses json files of a public NASCAR api. Variables in this api are rudimentary items you could see on a scoreboard, like lap times and positions, but they can be transformed to create more significant categories.

Before writing a script to grab data, I need to choose features that will be valuable within this model. To predict the time of a lap, I settled on three main categories:

1. The car's current performance
2. Tire condition
3. The speed of the track

Features containing information on the pace of the car differentiate them from other cars on the grid. The time of the last lap is one of those features. This measure is very fragile because many things can harm the time of a lap that are not indicitive of the car's overall pace. A more rigid feature getting added is a rolling median of all lap times in a run. The median begins when the green flag flies on a start or restart and ends at the next pit stop or caution. However, adding an aggregate feature to the dataset complicates the operations you are able to do while splitting  up the data for training/validation/testing. Since each lap is affected by laps before it and can affect laps after, data leakage will occur if laps within the same run are separated. The third and final performance predictor is the car's position on track. While this can give clues about a car's total pace throughout a day, it is more relevant to the amount of space on the race track. Car's in the front of the pack have clean are and space, while cars in the middle and back are stuck fighting in "The Dog Pound."

Tire condition is the most important factor in falloff, but I can't much complex data about tires. A pro team would be able to more from driver inputs and aggression, but individual car data is not present in the api. The features getting collected here are the number of laps since a caution, indicating temperature, and the number of laps since changing each tire, indicating wear.

The conditions of the race track affect the speed of every car. They affect each track differently; for example rubber being laid down on a concrete track has a more drastic change in handling compared to an asphalt track. Air temperature, humidity, cloud cover, and time(daylight) are all weather based. These are all pulled from a separate api for weather data, and mapped to a slop between hourly measurements. Total laps ran on track is alsoplaced  in this group because it signals the amount of rubber on the racing lines.

intro to script

```text
	#pseudocode
	#full code in github linked in appendix
	command line argument: race id
	for each year:
		get general race data where id matches
		store in array of dictionaries

	for each item in race array:
		pull weather data for each hour from openmeteo.com
		for each car in the race:
			get list of pit stops
			set variable initial values
			for each lap:
				if current lap car takes a pitstop:
					reset tires, reset run
				else if the current lap is an outlier by 20%:
					if this is the third consecutive outlier lap:
						reset run
				else:
					if the last lap wasn't recorded:
						record last lap and median
					else:
						record last lap and median
						append a dictionary of lap data to array of laps
						
	export arrap of lap dictionaries to csv
```

After running the script separately for a couple different racetracks, we can load the exported CSVs. For demonstrations in this report, I chose two tracks that each have two races per year. Las Vegas Motorspeedway is a 1.5 mile cookie cutter and hasn't had any major rule changes in the 5 year span.  Phoenix is a 1 mile flat egg shaped oval. In the last couple years it has had multiple tire compound changes and a horsepower adjustment, but when experimenting with models I didn't find that it had a major impact on results. The two datasets have 66,137 and 77,362 data points respectively.

```python
import pandas as pd
import statsmodels
phoenix = pd.read_csv('ngraces84.csv')
phoenix = statsmodels.tools.add_constant(phoenix)
phoenix_test = phoenix[phoenix.raceid == 5633]
phoenix = phoenix[phoenix.raceid != 5633]
vegas = pd.read_csv('ngraces42.csv')
vegas = statsmodels.tools.add_constant(vegas)
vegas_test = vegas[vegas.raceid == 5630]
vegas = vegas[vegas.raceid != 5630]
phoenix.head()
```

| lap_time | lap | run_laps | last_lap | run_median | position | rf_laps | lf_laps |time | temperature | humidity | cloud_cover |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 27.95 | 2 | 1 | 28.72 | 28.33 | 5 | 1 | 1 | 15.50 | 79.51 | 7.57 | 79.51 |
| 27.91 | 3 | 2 | 27.95 | 27.95 | 5 | 2 | 2 | 15.51 | 79.51 | 7.57 | 79.51 |
| 27.76 | 4 | 3 | 27.91 | 27.93 | 5 | 3 | 3 | 15.52 | 79.51 | 7.57 | 79.51 |
| 27.82 | 5 | 4 | 27.76 | 27.91 | 5 | 4 | 4 | 15.53 | 79.51 | 7.58 | 79.51 |
| 28.00 | 6 | 5 | 27.82 | 27.93 | 5 | 5 | 5 | 15.54 | 79.51 | 7.58 | 79.51 |


While loading each dataset, I'm setting aside one race worth of data to be used later as a testing set. This is part of the train/validate/test process that I will expand on more when selecting models. A constant variable is also getting added to the dataset for use in a linear model.

Plotting these features against the lap_time variable will reveals the shape of their relationships. This is important for when we are using least squares regression because [additive assumption and linear assumption].

```python
#Figure 1
import matplotlib.pyplot as plt
import numpy as np
vegas_labels = vegas.drop(['raceid', 'car', 'lap_time', 'run', 'lap'], axis=1).columns
nbins = [68, 50, 50, 37, 75, 75, 87, 87, 80, 80, 80, 80] #bins tuned to fit ranges
fig, axs = plt.subplots(4,3)
for i in range(3):
    for j in range(4):
        axs[j, i].hist2d(
			vegas[vegas_labels[3*j + i]], 
			vegas.lap_time, 
			bins = nbins[3*j + i], 
			norm = 'log', 
			cmap = 'Blues')
        axs[j, i].set_title(f"{vegas_labels[3*j + i]}")
fig.tight_layout()
```
![All variables against response lap_time](C:\Users\jhdon\Documents\dsai441\dsai441-laptime-prediction\images\vegas-sub.png)

Figure 1 shows each predictor collected by the script against the response variable lap_time. 

correlation between laps

curves on laps and position

confirms problems with weather data.

There are many factors affecting laptime that are not captured in this small group of predictors. The biggest contributor to unmodeled variance will be driver error. 

# Creating Models

many sets of data, create a process to select the permutation of data with least squares regression

cross validation, 

```python
import math
import numpy as np

def AddSquare(data):
    dataperm = data.copy()
    for i in range(len(data.columns)):
        dataperm.insert(dataperm.shape[1], f"{dataperm.columns[i]}square", dataperm[dataperm.columns[i]]**2)
    dataperm = dataperm.drop(['raceidsquare', 'carsquare', 'runsquare', 'lap_timesquare', 'rr_lapssquare', 'lr_lapssquare'], axis = 1)
    return dataperm

def AddLog(data):
    dataperm = data.copy()
    for i in range(len(data.columns)):
        dataperm.insert(dataperm.shape[1], f"{dataperm.columns[i]}log", [math.log(dataperm[dataperm.columns[i]][j]) if (dataperm[dataperm.columns[i]][j] > 0) else 0 for j in range(dataperm.shape[0]) ])
    dataperm = dataperm.drop(['raceidlog', 'carlog', 'runlog', 'lap_timelog', 'rr_lapslog', 'lr_lapslog'], axis = 1)
    return dataperm

def GetCorr(c1, c2):
    column = []
    for i in range(len(c1)):
        column.append(c1[i]*c2[i])
    return column

def AddCorr(data, indices):
    dataperm = data.copy()
    for i in indices:
        dataperm.insert(dataperm.shape[1], f"{dataperm[i[0]]}x{dataperm[i[1]]}", GetCorr(dataperm[i[0]], dataperm[i[1]]))
    return dataperm

def Drop(data, indices):
    dataperm = data.copy()
    dataperm.drop(indices, axis = 1)
    return dataperm
```
stepwise selection

```python
def StepwiseSelection(data):
    dataperm = data.copy()
    run_laps = dataperm.pop('run_laps')
    dataperm.insert(3, 'run_laps', run_laps)
    all_drops = [[]]
    best_mses = [BatchRegByRaceNaked(dataperm)]
    total_columns = len(data.columns)-5
    remaining_columns = total_columns
    for i in range(total_columns-1):
        mses = []
        drops = []
        for j in range(remaining_columns - 1):
            dataperm = data.copy()
            dataperm = dataperm.drop(all_drops[len(all_drops)-1], axis = 1)
            dataperm = dataperm.drop(dataperm.columns[j + 5], axis = 1)
            drops.append(dataperm.columns[j + 5])
            mse = BatchRegByRaceNaked(dataperm)
            mses.append(mse)
        remaining_columns -= 1
        best = mses[np.where(mses == np.min(mses))[0][0]]
        best_mses.append(best)
        all_drops.append([all_drops[len(all_drops) - 1] + [drops[np.where(mses == np.min(mses))[0][0]]]][0])
    overall_best = np.where(best_mses == np.min(best_mses))[0][0]
    return data.drop(all_drops[overall_best], axis = 1)
```

getting mses

```python
import statsmodels.api as sm
import statsmodels
def BatchRegByRace(df, perm):
    df = perm(df)
    run_laps = np.unique(df.run_laps)
    run_lap_ses  = np.zeros(len(run_laps))
    run_lap_count = np.zeros(len(run_laps))
    total_mses = []
    unique = np.unique(df.raceid)
    for i in range(len(unique)):
        tse = 0
        tsen = 0
        Xtest = df[df.raceid == unique[i]]
        Xtrain = df[df.raceid != unique[i]]
        Ytest = Xtest.lap_time
        Ytrain = Xtrain.lap_time
        Xtest = Xtest.drop(['raceid', 'car', 'run', 'lap_time'], axis = 1)
        Xtrain = Xtrain.drop(['raceid', 'car', 'run', 'lap_time'], axis = 1)
        model = sm.OLS(Ytrain, Xtrain).fit()
        for i in range(len(run_laps)):
            Xt1 = Xtest[Xtest['run_laps'] == run_laps[i]]
            Yt1 = (Ytest[Xtest['run_laps'] == run_laps[i]]).reset_index().lap_time
            if (Xt1.shape[0] != 0):
                prediction = model.predict(Xt1).reset_index(drop=True)
                for j in range(len(Yt1)):
                    run_lap_ses[i] += (Yt1[j] - prediction[j])**2
                    run_lap_count[i] += 1
                    tse += (Yt1[j] - prediction[j])**2
                    tsen += 1
                    #nth lap prediction here idk
        total_mses.append(tse/tsen)
    total_mse = np.sum(total_mses)/len(total_mses)
    run_lap_mses = np.zeros(len(run_laps))
    for i in range(len(run_laps)):
        run_lap_mses[i] = run_lap_ses[i] / run_lap_count[i]
    return total_mse, run_lap_mses

def BatchRegByRaceNaked(df):
    total_mses = []
    unique = np.unique(df.raceid)
    for i in range(len(unique)):
        run_laps = np.unique(df.run_laps)
        tse = 0
        tsen = 0
        Xtest = df[df.raceid == unique[i]]
        Xtrain = df[df.raceid != unique[i]]
        Ytest = Xtest.lap_time
        Ytrain = Xtrain.lap_time
        Xtest = Xtest.drop(['raceid', 'car', 'run', 'lap_time'], axis = 1)
        Xtrain = Xtrain.drop(['raceid', 'car', 'run', 'lap_time'], axis = 1)
        model = sm.OLS(Ytrain, Xtrain).fit()
        for i in range(len(run_laps)):
            Xt1 = Xtest[Xtest['run_laps'] == run_laps[i]]
            Yt1 = (Ytest[Xtest['run_laps'] == run_laps[i]]).reset_index().lap_time
            if (Xt1.shape[0] != 0):
                prediction = model.predict(Xt1).reset_index(drop=True)
                for j in range(len(Yt1)):
                    tse += (Yt1[j] - prediction[j])**2
                    tsen += 1
                    #nth lap prediction here idk
        total_mses.append(tse/tsen)
    total_mse = np.sum(total_mses)/len(total_mses)
    return total_mse
```

put shit in  list

```python
correlations = [['run_laps', 'rf_laps'], ['run_laps', 'lf_laps'], ['lf_laps', 'rf_laps'], ['temperature', 'humidity'], ['temperature', 'cloud_cover'], ['cloud_cover', 'humidity']]
def perm0(data):
    return data
def perm1(data):
    return StepwiseSelection(data)
def perm2(data):
    return AddSquare(data)
def perm3(data):
    return StepwiseSelection(AddSquare(data))
def perm4(data):
    return AddLog(data)
def perm5(data):
    return StepwiseSelection(AddLog(data))
def perm6(data):
    return AddCorr(data, correlations)
def perm7(data):
    return StepwiseSelection(AddCorr(data, correlations))
permutations = [perm0, perm1, perm2, perm3, perm4, perm5, perm6, perm7]
```

getting performance

```python
def GetModelPerformance(data, perms):
    results = []
    for perm in perms:
        results.append([BatchRegByRace(data, perm)])
    return results 

performance = GetModelPerformance(phoenix, permutations)

for i in range(len(performance)):
    print (performance[i][0][0])
```
|  | Unmodified | Square Term | Log Term | Interaction Term |
|---:|---|---|---|---|
| No Selection | 0.0917 | 0.0781 | 0.0763 | 0.0872 |
| Selection | 0.0911 | 0.775 | 0.0780 | 0.0872 |

extremes outweigh

mapping against lap to test theory

```python
#Figure 2
for model in performance:
    plt.plot(range(len(model[0][1])), model[0][1])
plt.legend([
	"Unmodified", 
	"Selection", 
	"Square Term", 
	"Square Term + Selection", 
	"Log Term", 
	"Log Term + Selection", 
	"Interaction Term", 
	"Interaction Term + Selection"])
```
![MSE of predictions on each lap of a run](C:\Users\jhdon\Documents\dsai441\dsai441-laptime-prediction\images\comparison-extreme.png)

extremes outweigh booty

```python
#Figure 3
for model in performance:
    plt.plot(range(len(model[0][1][5:85])), model[0][1][5:85])
plt.legend([
	"Unmodified", 
	"Selection", 
	"Square Term", 
	"Square Term + Selection", 
	"Log Term", 
	"Log Term + Selection", 
	"Interaction Term", 
	"Interaction Term + Selection"])
```
![MSE of predictions on each lap with start and end removed](C:\Users\jhdon\Documents\dsai441\dsai441-laptime-prediction\images\comparison.png)

outlier blablabla

```python
def TrainModel(data, perm):
    data = perm(data)
    X = data.drop(['raceid', 'car', 'run', 'lap_time'], axis = 1)
    Y = data.lap_time
    model = sm.OLS(Y, X).fit()
    return model

model = TrainModel(phoenix, perm4)
```

```python
def PredictNLaps(lastlaps, model, laps, perm):
    if 'generated' not in lastlaps.columns:
        lastlaps.insert(lastlaps.shape[1], 'generated', np.zeros(lastlaps.shape[0]), True)
        lastlaps.insert(lastlaps.shape[1], 'generatedlog', np.zeros(lastlaps.shape[0]), True)
    for i in range(laps):
        #print(lastlaps.iloc[lastlaps.shape[0] - 1:lastlaps.shape[0]].drop(['lap_time', 'run', 'generated', 'generatedlog','raceid', 'car'], axis=1).columns)
        prediction = model.predict((lastlaps.iloc[lastlaps.shape[0] - 1:lastlaps.shape[0]]).drop(['lap_time', 'run', 'raceid', 'car', 'generated', 'generatedlog'], axis=1))
        newrow = pd.DataFrame({
            'const':1,
            'raceid':lastlaps.iloc[lastlaps.shape[0]-1].raceid,
            'car':lastlaps.iloc[lastlaps.shape[0]-1].car,
            'run':lastlaps.iloc[lastlaps.shape[0]-1].run,
            'lap_time':prediction, 
            'lap':(lastlaps.iloc[lastlaps.shape[0]-1].lap + 1), 
            'run_laps':(lastlaps.iloc[lastlaps.shape[0]-1].run_laps + 1),
            'last_lap':(lastlaps.iloc[lastlaps.shape[0]-1].lap_time),
            'run_median':np.median(lastlaps.lap_time),
            'position':(lastlaps.iloc[lastlaps.shape[0]-1].position),
            'rf_laps':(lastlaps.iloc[lastlaps.shape[0]-1].rf_laps + 1),
            'rr_laps':(lastlaps.iloc[lastlaps.shape[0]-1].rr_laps + 1),
            'lf_laps':(lastlaps.iloc[lastlaps.shape[0]-1].lf_laps + 1),
            'lr_laps':(lastlaps.iloc[lastlaps.shape[0]-1].lr_laps + 1),
            'time':(lastlaps.iloc[lastlaps.shape[0]-1].time + lastlaps.iloc[lastlaps.shape[0]-1].lap_time/3600), #do math for time im so slee.py tired hi,
            'temperature':(lastlaps.iloc[lastlaps.shape[0]-1].temperature),
            'humidity':(lastlaps.iloc[lastlaps.shape[0]-1].humidity),
            'cloud_cover':(lastlaps.iloc[lastlaps.shape[0]-1].cloud_cover),
            'generated':1
        })
        newrow = perm(newrow)
        lastlaps = pd.concat([lastlaps, newrow])
        lastlaps = lastlaps.reset_index(drop=True)
    return lastlaps
```


```python
phoenix_test_perm = perm4(phoenix_test.reset_index(drop=True))
dh_r2 = phoenix_test_perm[(phoenix_test_perm.car == 5) & (phoenix_test_perm.run == 1)].reset_index(drop=True)
dh_r2_generated = dh_r2[phoenix_test_perm.run_laps < 8]
dh_r2_generated = PredictNLaps(dh_r2_generated, model, 38, perm4)

#Figure 4
plt.plot(dh_r2.run_laps, dh_r2.lap_time, ':', color='cornflowerblue')
plt.plot(dh_r2_generated[dh_r2_generated.generated == 0].run_laps, dh_r2_generated[dh_r2_generated.generated == 0].lap_time, linewidth = 3)
plt.plot(dh_r2_generated[dh_r2_generated.generated == 1].run_laps, dh_r2_generated[dh_r2_generated.generated == 1].lap_time, color='orangered', linewidth = 3)
plt.legend(["Future", "History", "Prediction"])
plt.title("Hendrick #5, LVMS Fall 2026, Second Run")
```
![A demonstration of lap times being recursively predicted beginning at lap 7](C:\Users\jhdon\Documents\dsai441\dsai441-laptime-prediction\images\dhpredtest-5270-1.png)

\pagebreak
links