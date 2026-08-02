from kaggle_environments import make
path = r"c:\Users\TEMP.stevefindjob.000\Desktop\kaggriculture\main.py"
for opp in ["starter", "random"]:
    monies = []
    for seed in range(2):
        env = make("kaggriculture", debug=True, configuration={"seed": seed})
        env.run([path, opp])
        final = env.steps[-1]
        farms = final[0].observation["farms"] if isinstance(final[0].observation, dict) else final[0].observation.farms
        monies.append((farms[0]["money"], farms[1]["money"]))
    print(opp, monies, "avg_ours", sum(m[0] for m in monies)/len(monies))
env = make("kaggriculture", debug=True)
env.run([path, path])
final = env.steps[-1]
farms = final[0].observation["farms"] if isinstance(final[0].observation, dict) else final[0].observation.farms
print("self", farms[0]["money"], farms[1]["money"])