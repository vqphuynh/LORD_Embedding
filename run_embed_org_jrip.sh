#!/bin/bash
if [ "${1}" == "" ]
then
  echo "Help: <m-estimate argument>"
  echo "Example: 0.1"
  exit
fi

echo "============================================================================================================="
echo "Start embedding original data jrip ...m-estimate=${1}"
echo "PATH = $PATH"

echo "Using machine: NodeId=$(hostname), IP=$(hostname --ip-address)"
echo -n "<Total Memory> <Free Memory>: "
free -h | grep Mem: | tr -s ' ' | cut -d' ' -f2,4

nohup python ./org_embed/run_embed_org_jrip.py ${1}&

# Get ID of the process running in background
PID=$!
echo "Background process ID: ${PID}"


# Monitor the master process status and keep connection
echo "" 
while :
do
  status=`ps | grep ${PID}`
  if [ "${status}" != "" ]
  then
    echo "Background process ID-${PID} is running."
    ./check_nodes.sh
    sleep 120
  else
    echo "Completed."
    break;
  fi
done

#Notify the completion by sound
#while :
#do
#  echo -ne '\007'
#  sleep 5
#done
