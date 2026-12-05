const form=document.getElementById("predict-form");
const button=document.getElementById("submit-btn");
const empty=document.getElementById("empty-state");
const result=document.getElementById("result-state");
const errorBox=document.getElementById("error-box");
const minutes=document.getElementById("minutes");
function showError(message){errorBox.textContent=message;errorBox.classList.remove("hidden");result.classList.add("hidden");empty.classList.add("hidden");}
function reset(){errorBox.classList.add("hidden");result.classList.add("hidden");empty.classList.remove("hidden");}
form.addEventListener("submit",async(event)=>{
 event.preventDefault();errorBox.classList.add("hidden");button.disabled=true;button.querySelector("span").textContent="Calculating estimate...";
 const payload={};
 ["Distance_km","Preparation_Time_min","Weather","Traffic_Level","Time_of_Day","Vehicle_Type"].forEach(id=>payload[id]=document.getElementById(id).value);
 try{
  const response=await fetch("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
  const data=await response.json();if(!response.ok||!data.success)throw new Error(data.error||"Could not generate prediction.");
  minutes.textContent=Number(data.prediction).toFixed(1);empty.classList.add("hidden");result.classList.remove("hidden");
 }catch(err){showError(err.message||"A network error occurred. Please try again.");}
 finally{button.disabled=false;button.querySelector("span").textContent="Predict delivery time";}
});
document.getElementById("reset-btn").addEventListener("click",reset);
