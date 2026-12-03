import modeling as M
import prep as P

data, _ = P.clean(P.join_sites(*P.load_raw()))
train, valid, test = P.time_split(P.add_features(data))
M.load_or_tune(train)
