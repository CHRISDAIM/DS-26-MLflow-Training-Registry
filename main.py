from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
import joblib

URL="https://archive.ics.uci.edu/static/public/357/occupancy+detection.zip"
FEATURES=["Temperature","Humidity","Light","CO2"]
NAME="room-occupancy"

def metrics(y,p,t=.5):
    return {"balanced_accuracy":round(balanced_accuracy_score(y,p>=t),4),
            "brier":round(brier_score_loss(y,p),4),"average_precision":round(average_precision_score(y,p),4)}

def train(data_dir):
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature
    from mlflow.tracking import MlflowClient
    path=fetch(data_dir,URL)
    train=csv_from_zip(path,"datatraining.txt")
    prior=csv_from_zip(path,"datatest.txt")
    test=csv_from_zip(path,"datatest2.txt")
    data=pd.concat([prior,train],ignore_index=True).sort_values("date")
    fit,dev=data[data.date<"2015-02-09"],data[data.date>="2015-02-09"]
    assert fit.date.max()<dev.date.min() and dev.date.max()<test.date.min()
    out=Path("artifacts");out.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{out.resolve()/'registry.db'}")
    mlflow.set_registry_uri(mlflow.get_tracking_uri())
    mlflow.set_experiment("occupancy-release")
    baseline=make_pipeline(StandardScaler(),LogisticRegression(max_iter=300))
    challenger=HistGradientBoostingClassifier(max_iter=80,learning_rate=.09,random_state=26)
    rows={}; candidates={}
    for name,model in (("logistic",baseline),("gradient_boosted",challenger)):
        with mlflow.start_run(run_name=name) as run:
            model.fit(fit[FEATURES],fit.Occupancy)
            p=model.predict_proba(dev[FEATURES])[:,1]
            vals=metrics(dev.Occupancy,p)
            uri=mlflow.sklearn.log_model(model,name="model",
                signature=infer_signature(fit[FEATURES],model.predict(fit[FEATURES])),
                serialization_format="cloudpickle",
                pip_requirements=["scikit-learn==1.8.0","cloudpickle>=3,<4","pandas>=2.2,<3"]).model_uri
            mlflow.log_params({"model":name,"training_rows":len(fit),"data_sha256":checksum(path)})
            mlflow.log_metrics({"dev_"+k:v for k,v in vals.items()})
            candidates[name]=(model,uri,vals,run.info.run_id)
            rows[name]={"validation":vals}
    # Select on validation Brier, preferring the simpler model on ties.
    choice=min(candidates,key=lambda k:candidates[k][2]["brier"])
    model,uri,_,run_id=candidates[choice]
    for name,(candidate,_,_,_) in candidates.items():
        rows[name]["test"]=metrics(test.Occupancy,candidate.predict_proba(test[FEATURES])[:,1])
    final=rows[choice]["test"]
    gate=final["balanced_accuracy"]>=.9 and final["brier"]<.12
    if gate:
        reg=mlflow.register_model(uri,NAME)
        client=MlflowClient()
        client.set_registered_model_alias(NAME,"champion",reg.version)
        release={"name":NAME,"version":int(reg.version),"model":choice,"run_id":run_id}
        # Resolve registry alias, verify selected probabilities, and export portable artifact.
        registered=mlflow.sklearn.load_model(f"models:/{NAME}@champion")
        np.testing.assert_allclose(registered.predict_proba(test[FEATURES].head(32)),model.predict_proba(test[FEATURES].head(32)))
        joblib.dump({"model":registered,"release":release},out/"occupancy.joblib")
    else:
        release=None
        # Do not leave a previous export masquerading as the current validated build.
        out.joinpath("occupancy.joblib").unlink(missing_ok=True)
    report({"decision":"Validation-selected model promoted only if the locked later test satisfies both release thresholds.",
            "data_sha256":{path.name:checksum(path)},
            "validation":{"fit_rows":len(fit),"validation_rows":len(dev),"test_rows":len(test),
                          "candidate_metrics":rows,"gate_passed":gate},
            "release":release})

if __name__=="__main__": train(read_args().data_dir)
