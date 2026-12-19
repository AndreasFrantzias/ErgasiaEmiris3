#include "split.hpp"

using namespace std;

//split data into train,validation or test
Split load_split(const string& path){
    //open file
    ifstream in(path);
    if(!in){
        throw runtime_error("cannot open split file: " + path);
    }

    string line;
    Split split;
    int linenum=0;

    //parse lines
    while(getline(in,line)){
        ++linenum;
        
        //check lines arguments (example name = "v_bird",settype="validation" )
        string name,settype;
        istringstream fields(line);

        if(!(fields >> name)) continue;
        if(!(fields >> settype)) throw runtime_error("invalid line in split file: " + to_string(linenum));

        if(settype == "train") split.train.push_back(name);
        else if (settype == "validation") split.validation.push_back(name);
        else if (settype == "test") split.test.push_back(name);
        else throw runtime_error("unknown settype in split file: " + to_string(linenum));
    }

    return split;
}