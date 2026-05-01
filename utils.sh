#!/bin/bash

#colourize common printing
good () {
  echo -e "\e[0;32m${1}\e[0m"
}
info () {
  echo -e "\e[0;35m${1}\e[0m"
}
warning () {
  echo -e "\e[0;33m${1}\e[0m"
}
error () {
  echo -e "\e[0;31m${1}\e[0m"
}

